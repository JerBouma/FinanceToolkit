"""Distress Models Module"""

__docformat__ = "google"

from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.economics.sources import bea_model
from financetoolkit.helpers import (
    add_score_zone,
    calendar_periods,
    check_trailing,
    get_goodwill_and_intangible_assets,
    mask_non_trading_days,
    slice_periods,
    trailing_sum,
)
from financetoolkit.models import helpers
from financetoolkit.models.distress import (
    altman_model,
    chs_model,
    credit_model,
    fulmer_model,
    grover_model,
    ohlson_model,
    runway_model,
    shumway_model,
    springate_model,
    taffler_model,
    zmijewski_model,
)
from financetoolkit.models.valuation import damodaran_model
from financetoolkit.options import options_model
from financetoolkit.ratios import liquidity_model, valuation_model
from financetoolkit.ratios.helpers import unreported_as_missing
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
)
from financetoolkit.utilities.transform_model import transform_result

# ruff: noqa: E501

logger = get_logger()

# The rows of get_merton_distance_to_default per method after the equity value, equity
# volatility and default point, the probability of default last: the score the factor
# analysis ranks the companies on.
MERTON_METHOD_METRICS = {
    "merton": [
        "Asset Value",
        "Asset Volatility",
        "Debt Value",
        "Credit Spread",
        "Recovery Rate",
        "Expected Loss",
        "Distance to Default",
        "Probability of Default",
    ],
    "iterative": [
        "Asset Value",
        "Asset Volatility",
        "Asset Drift",
        "Distance to Default",
        "Probability of Default",
    ],
    "naive": [
        "Past Return",
        "Asset Value",
        "Asset Volatility",
        "Distance to Default",
        "Probability of Default",
    ],
    "black_cox": [
        "Asset Value",
        "Asset Volatility",
        "Distance to Default",
        "Probability of Default",
    ],
    "creditgrades": [
        "Debt Per Share",
        "Asset Volatility",
        "Survival Probability",
        "Credit Spread",
        "Probability of Default",
    ],
}


@check_trailing
@filter_shown_columns
@track_sources
class DistressModels:
    """
    Bankruptcy and credit risk models.

    They are the Altman, Ohlson, Zmijewski, Springate, Grover, Fulmer, Taffler and
    Campbell-Hilscher-Szilagyi scores, Merton's distance to default and the synthetic credit
    rating.
    """

    @handle_errors
    def get_altman_z_score(
        self,
        diluted: bool = True,
        method: str = "original",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        zone: bool = False,
        rating: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculates the Altman Z-Score, a financial metric used to predict the likelihood of a
        company going bankrupt.

        The Altman Z-Score predicts bankruptcy from several accounting ratios at once rather than from one ratio at
        a time. Edward Altman introduced it in 1968: with multiple discriminant analysis he weighed the ratios of 66
        US manufacturers, half of which had filed for bankruptcy, into one score that best separates the companies
        that failed from those that did not.

        Every version of the score combines the liquidity, the accumulated and the current profitability and the
        leverage of a company, each scaled by its total assets or liabilities, and reads the result against two
        cut-offs: below the lower one companies resembled those that failed (the distress zone), above the upper
        one those that survived (the safe zone), and in between lies a grey zone.

        Share buybacks charged to retained earnings and accumulated losses both lower the retained earnings term, so
        a company that returns most of its earnings scores lower without being closer to distress, which is why the
        score is best read as a trend and next to its equity term. None of the versions is meant for banks or
        insurers, whose working capital and sales do not have the meaning the models were estimated on.

        A warning names the banks, insurers, brokers and lenders among the tickers: those whose company profile
        puts them in such an industry, or that report no cost of goods sold in most periods.

        The Altman Z-Score is the original model of Altman (1968), estimated on listed US manufacturers. It measures
        the equity cushion at the market value of the shares, so a falling share price lowers the score before the
        accounts show any distress.

        The formula for the Altman Z-Score starts from five ratios: $$X_1$$ the working capital, $$X_2$$ the retained
        earnings and $$X_3$$ the earnings before interest and taxes (EBIT), each over the total assets, $$X_4$$ the market
        value of the equity over the total liabilities and $$X_5$$ the sales over the total assets:

        - X_1 = Working Capital / Total Assets
        - X_2 = Retained Earnings / Total Assets
        - X_3 = EBIT / Total Assets
        - X_4 = Market Value of Equity / Total Liabilities
        - X_5 = Sales / Total Assets

        It weighs them with the coefficients of the discriminant function into the score Z:

        - Z = 1.2 * X_1 + 1.4 * X_2 + 3.3 * X_3 + 0.6 * X_4 + 1.0 * X_5

        A score below 1.81 falls in the distress zone, one above 2.99 in the safe zone, and one in between in the
        grey zone. The model was estimated on listed manufacturers, and its cut-offs are not meant for banks,
        insurers or most service companies.

        The Altman Z'-Score is the version for private manufacturers that Altman (1983) estimated with the book value
        of the equity in place of its market value, as a private company has no share price. Every coefficient was
        estimated again, so the score is not the Altman Z-Score with one term replaced.

        The formula for the Altman Z'-Score starts from five ratios: $$X_1$$ the working capital, $$X_2$$ the retained
        earnings and $$X_3$$ the earnings before interest and taxes (EBIT), each over the total assets, $$X_4$$ the book
        value of the equity (the total shareholder equity) over the total liabilities and $$X_5$$ the sales over the total
        assets:

        - X_1 = Working Capital / Total Assets
        - X_2 = Retained Earnings / Total Assets
        - X_3 = EBIT / Total Assets
        - X_4 = Total Shareholder Equity / Total Liabilities
        - X_5 = Sales / Total Assets

        It weighs them with the coefficients of the private model into the score Z:

        - Z = 0.717 * X_1 + 0.847 * X_2 + 3.107 * X_3 + 0.420 * X_4 + 0.998 * X_5

        A score below 1.23 falls in the distress zone, one above 2.90 in the safe zone, and one in between in the
        grey zone. It needs no share price, so it can be calculated for any company with a balance sheet.

        The Altman Z''-Score leaves out the sales to total assets ratio, as asset turnover differs most between
        industries, so that the score fits non-manufacturers and companies outside the United States (Altman,
        Hartzell and Peck, 1995). It uses the book value of the equity, as the Altman Z'-Score does.

        The formula for the Altman Z''-Score starts from four ratios: $$X_1$$ the working capital, $$X_2$$ the retained
        earnings and $$X_3$$ the earnings before interest and taxes (EBIT), each over the total assets, and $$X_4$$ the
        book value of the equity (the total shareholder equity) over the total liabilities:

        - X_1 = Working Capital / Total Assets
        - X_2 = Retained Earnings / Total Assets
        - X_3 = EBIT / Total Assets
        - X_4 = Total Shareholder Equity / Total Liabilities

        It weighs them with the coefficients of the non-manufacturing model into the score Z:

        - Z = 6.56 * X_1 + 3.26 * X_2 + 6.72 * X_3 + 1.05 * X_4

        A score below 1.10 falls in the distress zone, one above 2.60 in the safe zone, and one in between in the
        grey zone.

        The Altman Emerging Market Score (Z''-EM) is the Altman Z''-Score plus a constant of 3.25, which Altman set
        so that a score of zero or below matches a bond rated D. With the constant the scores line up with the bond
        ratings of emerging market companies, so a company can be given the rating whose median score is nearest
        (Altman, Hartzell and Peck, 1995; Altman, 2005).

        The formula for the Altman Emerging Market Score starts from four ratios: $$X_1$$ the working capital, $$X_2$$ the
        retained earnings and $$X_3$$ the earnings before interest and taxes (EBIT), each over the total assets, and
        $$X_4$$ the book value of the equity (the total shareholder equity) over the total liabilities:

        - X_1 = Working Capital / Total Assets
        - X_2 = Retained Earnings / Total Assets
        - X_3 = EBIT / Total Assets
        - X_4 = Total Shareholder Equity / Total Liabilities

        It weighs them with the coefficients of the Altman Z''-Score and adds the constant into the score Z:

        - Z = 3.25 + 6.56 * X_1 + 3.26 * X_2 + 6.72 * X_3 + 1.05 * X_4

        A score below 4.35 falls in the distress zone, one above 5.85 in the safe zone, and one in between in the
        grey zone: the cut-offs of the Altman Z''-Score plus the constant.

        Also known as:
        - Altman Z-Score: Z-Score, Altman Z-score, bankruptcy prediction score
        - Altman Z'-Score: Z'-Score, Z prime score, private company Z-Score
        - Altman Z''-Score: Z''-Score, Z double prime score, non-manufacturing Z-Score
        - Altman Emerging Market Score: Z''-EM, EM score, emerging market Z-Score

        Args:
            diluted (bool, optional): Whether to use diluted shares outstanding in the market value of equity of
                the "original" model. Defaults to True.
            method (str, optional): The variant of the Altman Z-Score. Options are: "original" (Altman Z-Score,
                listed manufacturers, market value of equity), "private" (Altman Z'-Score, book value of equity),
                "non-manufacturing" (Altman Z''-Score, book value of equity, no sales term) or "emerging" (Altman
                Emerging Market Score, the Altman Z''-Score plus 3.25). Defaults to "original".
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods the flows are summed over; the balances
                are those at the end of the period, the statement-date figures the score was estimated on.
                The window counts calendar periods, so a period without a report makes it NaN. Defaults to
                None, which is 4 on quarterly data (a trailing twelve months), as the score was estimated
                on yearly statements.
            zone (bool, optional): Whether to add a "Zone" row per ticker: "Distress" below the lower cut-off of
                the chosen model, "Grey" up to the upper one and "Safe" from it (see above). Not with growth or
                standardize. Defaults to False.
            rating (bool, optional): Whether to add a "Rating Equivalent" row per ticker: the S&P rating
                whose median score is nearest, from Altman's bond rating equivalents of the Z''-EM score
                (the Z''-Score plus 3.25), the US medians per rating of 2013 (AAA/AA+ 8.80, A 6.94,
                BBB 5.75, BB 5.52, B 4.03, CCC 2.57, CC/D 0.05). Only with the "non-manufacturing" and
                "emerging" methods, and not with growth or standardize. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the Altman Z-Score of the chosen model and its components.

        Notes:
            - The Altman Z-Score is a financial metric used to predict the likelihood of a company going bankrupt.
            - The original Z-Score is most effective when used to analyze listed manufacturing companies with
            assets of $1 million or more. The Z'-Score uses the book value of equity, so it needs no share
            price, and the Z''-Score and Z''-EM score leave out sales to total assets.
            - The book value of equity is the Total Shareholder Equity, which excludes minority interests.
            - EBIT is the reported Operating Income, as in the EBIT based ratios of the Ratios module.
            - The market value of equity is the closing share price at the end of the fiscal period (the
            filing day with `point_in_time`) times the period's weighted average shares, taken at the date
            of the balance sheet it is compared with.

        References:
            - Altman Z-Score: Altman, E. I. (1968). Financial Ratios, Discriminant Analysis and the Prediction of
            Corporate Bankruptcy. The Journal of Finance, 23(4), 589-609.
            - Altman Z'-Score, Altman Z''-Score: Altman, E. I. (1983). Corporate Financial Distress: A Complete Guide
            to Predicting, Avoiding, and Dealing with Bankruptcy. John Wiley & Sons.
            - Altman Z-Score, Altman Z'-Score, Altman Z''-Score: Altman, E. I. (2000). Predicting Financial Distress
            of Companies: Revisiting the Z-Score and ZETA Models. Working paper, New York University.
            - Altman Z''-Score, Altman Emerging Market Score: Altman, E. I., Hartzell, J. and Peck, M. (1995).
            Emerging Markets Corporate Bonds: A Scoring System. Salomon Brothers.
            - Altman Emerging Market Score: Altman, E. I. (2005). An Emerging Market Credit Scoring System for
            Corporate Bonds. Emerging Markets Review, 6(4), 311-323.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["MCD", "NFLX", "UBER"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_altman_z_score(method="non-manufacturing").xs("Altman Z-Score", level=1)
        ```

        Which returns:

        |      |    2021 |    2022 |    2023 |    2024 |   2025 |
        |:-----|--------:|--------:|--------:|--------:|-------:|
        | MCD  |  5.0735 |  5.1966 |  5.1302 |  5.3948 | 5.1966 |
        | NFLX |  2.379  |  2.8961 |  3.3806 |  4.3943 | 5.2949 |
        | UBER | -2.0375 | -3.3028 | -1.6181 | -0.0662 | 1.0641 |
        """
        # The score was estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        check_option("method", method, altman_model.ALTMAN_COEFFICIENTS)
        if rating and method not in ("non-manufacturing", "emerging"):
            raise InvalidArgumentError(
                "The rating equivalents are those of the Z''-EM score, so rating=True needs "
                'method="emerging" or method="non-manufacturing", not method="'
                f'{method}".'
            )

        altman_z_score = {}

        def balance_item(item: str) -> pd.DataFrame:
            """A balance sheet item at the end of the period."""
            return self._balance_sheet_statement.loc[:, item, :]

        total_assets = balance_item("Total Assets")
        total_liabilities = balance_item("Total Liabilities")

        working_capital = liquidity_model.get_working_capital(
            balance_item("Total Current Assets"),
            balance_item("Total Current Liabilities"),
        )

        altman_z_score["Working Capital to Total Assets"] = (
            altman_model.get_working_capital_to_total_assets_ratio(
                working_capital=working_capital,
                total_assets=total_assets,
            )
        )

        altman_z_score["Retained Earnings to Total Assets"] = (
            altman_model.get_retained_earnings_to_total_assets_ratio(
                retained_earnings=balance_item("Retained Earnings"),
                total_assets=total_assets,
            )
        )

        altman_z_score["EBIT to Total Assets"] = (
            altman_model.get_earnings_before_interest_and_taxes_to_total_assets_ratio(
                ebit=self._earnings_before_interest_and_taxes(trailing),
                total_assets=total_assets,
            )
        )

        if method == "original":
            share_prices = self._period_prices()

            average_shares = self._income_statement.loc[
                :,
                (
                    "Weighted Average Shares Diluted"
                    if diluted
                    else "Weighted Average Shares"
                ),
                :,
            ]

            market_cap = valuation_model.get_market_cap(
                share_price=share_prices,
                total_shares_outstanding=average_shares,
            )

            equity_ratio_name = "Market Value to Total Liabilities"
            altman_z_score[equity_ratio_name] = (
                altman_model.get_market_value_of_equity_to_book_value_of_total_liabilities_ratio(
                    market_value_of_equity=market_cap,
                    total_liabilities=total_liabilities,
                )
            )
        else:
            equity_ratio_name = "Book Value to Total Liabilities"
            altman_z_score[equity_ratio_name] = (
                altman_model.get_book_value_of_equity_to_book_value_of_total_liabilities_ratio(
                    book_value_of_equity=balance_item("Total Shareholder Equity"),
                    total_liabilities=total_liabilities,
                )
            )

        # The Z''-Score and Z''-EM score have no sales term.
        if method in ("original", "private"):
            revenue = self._income_statement.loc[:, "Revenue", :]
            altman_z_score["Sales to Total Assets"] = (
                altman_model.get_sales_to_total_assets_ratio(
                    sales=trailing_sum(revenue, trailing),
                    total_assets=total_assets,
                )
            )

        altman_z_score["Altman Z-Score"] = altman_model.get_altman_z_score(
            working_capital_to_total_assets_ratio=altman_z_score[
                "Working Capital to Total Assets"
            ],
            retained_earnings_to_total_assets_ratio=altman_z_score[
                "Retained Earnings to Total Assets"
            ],
            earnings_before_interest_and_taxes_to_total_assets_ratio=altman_z_score[
                "EBIT to Total Assets"
            ],
            equity_to_total_liabilities_ratio=altman_z_score[equity_ratio_name],
            sales_to_total_assets_ratio=altman_z_score.get("Sales to Total Assets"),
            method=method,
        )

        self._warn_financial_companies("Altman Z-Score")

        altman_results = self._finalize_components(
            altman_z_score,
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

        if zone and not growth and not standardize:
            altman_results = add_score_zone(
                altman_results,
                "Altman Z-Score",
                list(altman_model.ALTMAN_CUT_OFFS[method]),
                ["Distress", "Grey", "Safe"],
            )

        if rating and not growth and not standardize:
            # The medians are of the Z''-EM score, the Z''-Score plus its constant of 3.25.
            offset = (
                0.0
                if method == "emerging"
                else altman_model.ALTMAN_COEFFICIENTS["emerging"][-1]
            )
            ratings = list(reversed(credit_model.ALTMAN_RATING_MEDIANS))
            medians = list(reversed(credit_model.ALTMAN_RATING_MEDIANS.values()))
            altman_results = add_score_zone(
                altman_results,
                "Altman Z-Score",
                [
                    (lower + upper) / 2 - offset
                    for lower, upper in zip(medians, medians[1:], strict=False)
                ],
                ratings,
                name="Rating Equivalent",
            )

        return altman_results

    def _gross_national_product_price_level(self, columns: pd.PeriodIndex) -> pd.Series:
        """
        The US GNP implicit price deflator rebased to 1968 = 100, the price-level index of
        Ohlson's SIZE term, per statement period: the deflator of the year the period falls
        in, and for a year the U.S. Bureau of Economic Analysis has not published yet, the
        latest published year. NaN, with a warning, when the deflator cannot be retrieved.
        """
        deflator = bea_model.get_gross_national_product_deflator()
        if deflator.empty:
            logger.warning(
                "The GNP price deflator of the U.S. Bureau of Economic Analysis could not be "
                "retrieved, so the Ohlson O-Score's Log of Total Assets and the score are NaN."
            )
            return pd.Series(float("nan"), index=columns)

        yearly = deflator["United States"].dropna()
        yearly = yearly / yearly[pd.Period("1968", freq="Y")] * 100
        years = columns.asfreq("Y")
        yearly = yearly.reindex(
            pd.period_range(
                yearly.index.min(), max(yearly.index.max(), years.max()), freq="Y"
            )
        ).ffill()

        return pd.Series(yearly.reindex(years).to_numpy(), index=columns)

    @handle_errors
    def get_ohlson_o_score(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculates the Ohlson O-Score, a financial metric used to predict the likelihood of a
        company going bankrupt.

        The Ohlson O-Score predicts how likely a company is to go bankrupt from nine accounting variables
        covering its size, leverage, liquidity and profitability. Unlike the Altman Z-Score, which is built with
        multiple discriminant analysis, its coefficients come from a fitted logistic regression (logit) model.

        The Z-Score is only meaningful against Altman's empirically derived threshold bands, while the O-Score is
        directly interpretable as a probability of bankruptcy once passed through the logistic transform.

        The formula for the Ohlson O-Score is as follows:

            - SIZE = ln(Total Assets / GNP Price Level Index)
            - TLTA = Total Liabilities / Total Assets
            - WCTA = Working Capital / Total Assets
            - CLCA = Current Liabilities / Current Assets
            - OENEG = 1 if Total Liabilities > Total Assets
            - OENEG = 0 if Total Liabilities <= Total Assets
            - NITA = Net Income / Total Assets
            - FUTL = Operating Cash Flow / Total Liabilities
            - INTWO = 1 if max(Net Income, Net Income(t-1)) < 0
            - INTWO = 0 if max(Net Income, Net Income(t-1)) >= 0
            - CHIN = (Net Income - Net Income(t-1)) / (abs(Net Income) + abs(Net Income(t-1)))
            - O Score = -1.32 - 0.407 * SIZE + 6.03 * TLTA - 1.43 * WCTA + 0.0757 * CLCA -
              1.72 * OENEG - 2.37 * NITA - 1.83 * FUTL + 0.285 * INTWO - 0.521 * CHIN
            - Bankruptcy Probability = 1 / (1 + exp(-O Score))

        Where OENEG is 1 when the total liabilities exceed the total assets and 0 otherwise, INTWO is 1 when the
        net income was negative in both of the last two years and 0 otherwise and Net Income(t-1) is the net income
        of the year before (on quarterly data that of the same quarter a year earlier).

        The Ohlson O-Score can be interpreted as follows:

            - Ohlson's (1980) original cutoff is a bankruptcy probability of 0.038 (3.8%), the
            threshold that minimized the sum of Type I and Type II misclassification errors on his
            sample. It is deliberately far below the naive 0.50 midpoint because bankruptcy is a
            rare event. Equivalently, in raw O-Score terms the cutoff sits at $$ln(0.038 / 0.962)$$,
            i.e. approximately -3.23.
            - A higher probability indicates a higher likelihood of bankruptcy.

        Also known as: Ohlson O-Score, O-Score.

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods the flows are summed over; the balances
                are those at the end of the period, the statement-date figures the score was estimated on.
                The window counts calendar periods, so a period without a report makes it NaN. Defaults to
                None, which is 4 on quarterly data (a trailing twelve months), as the score was estimated
                on yearly statements.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the Ohlson O-Score, its bankruptcy probability, and its
            components.

        Notes:
            - The GNP Price-Level Index is the US implicit price deflator of the gross national
            product (U.S. Bureau of Economic Analysis, NIPA table 1.7.9) rebased to 1968 = 100, as in
            Ohlson (1980), of the year each period falls in; a year not published yet uses the latest
            published one. It is the US price level for every company, as in Ohlson's US sample, and the
            total assets are in the units of the statements, so for companies reporting in another
            currency the SIZE term (and the 0.038 cutoff) is only indicative.
            - Ohlson's original FUTL term uses "Funds from Operations", an accounting-flow concept that
            predates standardized cash flow statements. This implementation approximates Funds from
            Operations with Operating Cash Flow.
            - The Beneish M-Score, Altman Z-Score, Piotroski F-Score and Ohlson O-Score use the same
            normalized financial statements as their input.
            - As with the other bankruptcy and distress models, this is a probabilistic, not a
            definitive, indicator and should be combined with further fundamental analysis.

        References:
        - Ohlson, James A. "Financial Ratios and the Probabilistic Prediction of Bankruptcy." Journal of
        Accounting Research, Vol. 18, No. 1, 1980, pp. 109-131.

        Note that the first year is NaN because the Change in Net Income and Negative Income
        Indicator components require a prior year to compare against. On quarterly data both
        compare with the same quarter a year earlier.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CCL", "RCL", "NCLH"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_ohlson_o_score().xs("Ohlson O-Score", level=1)
        ```

        Which returns:

        |      |    2021 |    2022 |    2023 |    2024 |    2025 |
        |:-----|--------:|--------:|--------:|--------:|--------:|
        | CCL  | -3.1546 | -2.808  | -3.5648 | -4.1767 | -4.1103 |
        | NCLH | -1.8134 | -1.4699 | -2.4151 | -2.6099 | -2.3287 |
        | RCL  | -2.3939 | -2.4157 | -3.5705 | -3.7051 | -4.0142 |
        """
        # The score was estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        ohlson_o_score = {}

        current_assets = self._balance_sheet_statement.loc[:, "Total Current Assets", :]
        current_liabilities = self._balance_sheet_statement.loc[
            :, "Total Current Liabilities", :
        ]
        total_assets = self._balance_sheet_statement.loc[:, "Total Assets", :]
        total_liabilities = self._balance_sheet_statement.loc[:, "Total Liabilities", :]
        net_income = trailing_sum(
            self._income_statement.loc[:, "Net Income", :], trailing
        )
        operating_cash_flow = trailing_sum(
            self._cash_flow_statement.loc[:, "Operating Cash Flow", :], trailing
        )

        working_capital = liquidity_model.get_working_capital(
            current_assets,
            current_liabilities,
        )

        ohlson_o_score["Log of Total Assets"] = ohlson_model.get_log_of_total_assets(
            total_assets=total_assets,
            price_level_index=self._gross_national_product_price_level(
                total_assets.columns
            ),
        )

        ohlson_o_score["Total Liabilities to Total Assets"] = (
            ohlson_model.get_total_liabilities_to_total_assets_ratio(
                total_liabilities=total_liabilities,
                total_assets=total_assets,
            )
        )

        ohlson_o_score["Working Capital to Total Assets"] = (
            altman_model.get_working_capital_to_total_assets_ratio(
                working_capital=working_capital,
                total_assets=total_assets,
            )
        )

        ohlson_o_score["Current Liabilities to Current Assets"] = (
            ohlson_model.get_current_liabilities_to_current_assets_ratio(
                current_liabilities=current_liabilities,
                current_assets=current_assets,
            )
        )

        ohlson_o_score["Negative Equity Indicator"] = (
            ohlson_model.get_negative_equity_indicator(
                total_liabilities=total_liabilities,
                total_assets=total_assets,
            )
        )

        ohlson_o_score["Net Income to Total Assets"] = (
            ohlson_model.get_net_income_to_total_assets_ratio(
                net_income=net_income,
                total_assets=total_assets,
            )
        )

        ohlson_o_score["Funds from Operations to Total Liabilities"] = (
            ohlson_model.get_funds_from_operations_to_total_liabilities_ratio(
                funds_from_operations=operating_cash_flow,
                total_liabilities=total_liabilities,
            )
        )

        # Ohlson defines both terms on the last two years, so quarterly data is compared with the
        # same quarter a year earlier, as Piotroski and Beneish do.
        comparison_lag = 4 if self._quarterly else 1

        ohlson_o_score["Negative Income Indicator"] = (
            ohlson_model.get_negative_income_indicator(
                net_income=net_income,
                lag=comparison_lag,
            )
        )

        ohlson_o_score["Change in Net Income"] = (
            ohlson_model.get_change_in_net_income_ratio(
                net_income=net_income,
                lag=comparison_lag,
            )
        )

        ohlson_o_score["Ohlson O-Score"] = ohlson_model.get_ohlson_o_score(
            log_of_total_assets=ohlson_o_score["Log of Total Assets"],
            total_liabilities_to_total_assets_ratio=ohlson_o_score[
                "Total Liabilities to Total Assets"
            ],
            working_capital_to_total_assets_ratio=ohlson_o_score[
                "Working Capital to Total Assets"
            ],
            current_liabilities_to_current_assets_ratio=ohlson_o_score[
                "Current Liabilities to Current Assets"
            ],
            negative_equity_indicator=ohlson_o_score["Negative Equity Indicator"],
            net_income_to_total_assets_ratio=ohlson_o_score[
                "Net Income to Total Assets"
            ],
            funds_from_operations_to_total_liabilities_ratio=ohlson_o_score[
                "Funds from Operations to Total Liabilities"
            ],
            negative_income_indicator=ohlson_o_score["Negative Income Indicator"],
            change_in_net_income_ratio=ohlson_o_score["Change in Net Income"],
        )

        ohlson_o_score["Ohlson Bankruptcy Probability"] = (
            ohlson_model.get_ohlson_bankruptcy_probability(
                ohlson_o_score=ohlson_o_score["Ohlson O-Score"],
            )
        )

        return self._finalize_components(
            ohlson_o_score,
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_errors
    def get_zmijewski_score(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        zone: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculates the Zmijewski Score, a financial metric used to predict the likelihood of a
        company going bankrupt.

        The Zmijewski Score estimates how likely a company is to go bankrupt from three ratios, its return on
        assets, its leverage and its liquidity, and turns them into a probability rather than a zone, which suits
        a lender or investor who wants to rank companies by their risk of failure. Zmijewski (1984) estimated it
        with a probit model on listed US industrial companies, a different technique from the discriminant
        analysis of the Altman Z-Score and the logistic regression of the Ohlson O-Score (Ohlson, 1980), and with
        fewer ratios than either. The paper itself is about method: it shows how oversampling bankrupt companies,
        and leaving out companies whose data is incomplete, bias the estimates of such models.

        The formula for the Zmijewski Score is as follows:

        - Net Income to Total Assets = Net Income / Total Assets
        - Total Liabilities to Total Assets = Total Liabilities / Total Assets
        - Current Assets to Current Liabilities = Current Assets / Current Liabilities
        - X = -4.336 - 4.513 * Net Income to Total Assets + 5.679 * Total Liabilities to Total Assets -
          0.004 * Current Assets to Current Liabilities
        - Bankruptcy Probability = Phi(X)

        Where Net Income is the bottom line of the income statement, Total Assets, Total Liabilities, Current
        Assets and Current Liabilities the balances at the end of the period, X the Zmijewski Score and $$Phi$$ the
        standard normal cumulative distribution function. On quarterly data the Net Income is summed over the
        trailing four quarters, as the score was estimated on yearly statements.

        A score of 0 is a bankruptcy probability of 0.5, the point from which the model classifies a company as
        bankrupt; every step up in the score raises the probability, and a negative score means a probability
        below one half. Almost all of the score comes from the return on assets and the leverage: the weight on
        the current ratio is so small that liquidity hardly moves it. That makes it a measure of how indebted
        and how profitable a company is, and it is best read next to the company's own history, its peers and
        the Ohlson O-Score, which adds size, liquidity and the change in earnings.

        The probability is only as good as the sample it was fitted on, which had its own bankruptcy rate,
        industries and decade, so it is a ranking more than a calibrated chance of failure today. The leverage
        term takes the book liabilities, so a company with negative equity after large buybacks, as some
        profitable companies have, shows a liabilities to assets ratio above one and a high probability without
        being close to failure. Since IFRS 16 and ASC 842 put lease liabilities on the balance sheet, airlines,
        retailers and other lease-heavy companies carry more liabilities than the companies of the sample did,
        which raises their score. Banks and insurers, whose liabilities are their business, fall outside it.

        A warning names the banks, insurers, brokers and lenders among the tickers: those whose company profile
        puts them in such an industry, or that report no cost of goods sold in most periods.

        Also known as: Zmijewski Score, ZFC score.

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods the flows are summed over; the balances
                are those at the end of the period, the statement-date figures the score was estimated on.
                The window counts calendar periods, so a period without a report makes it NaN. Defaults to
                None, which is 4 on quarterly data (a trailing twelve months), as the score was estimated
                on yearly statements.
            zone (bool, optional): Whether to add a "Zone" row per ticker: "Distress" from a score of 0, a
                bankruptcy probability of 0.5 and up (Zmijewski's classification), "Safe" below it. Not with
                growth or standardize. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the Zmijewski Score, its bankruptcy probability, and its
            components.

        Notes:
            - Unlike the Ohlson O-Score, which uses a logistic (sigmoid) link to convert its score into
            a probability, the Zmijewski Score uses a probit link (the standard normal CDF). Applying a
            logistic transform to the Zmijewski Score instead would produce an incorrect probability.
            - As with the Altman Z-Score, Piotroski F-Score, Beneish M-Score and Ohlson O-Score, this is
            a probabilistic, not a definitive, indicator and should be combined with further fundamental
            analysis.

        References:
        - Zmijewski, Mark E. "Methodological Issues Related to the Estimation of Financial Distress
        Prediction Models." Journal of Accounting Research, Vol. 22, 1984, pp. 59-82.
        https://doi.org/10.2307/2490859
        - Ohlson, James A. "Financial Ratios and the Probabilistic Prediction of Bankruptcy." Journal of
        Accounting Research, Vol. 18, No. 1, 1980, pp. 109-131. https://doi.org/10.2307/2490395
        - IFRS Foundation, IFRS 16 Leases: https://www.ifrs.org/issued-standards/list-of-standards/ifrs-16-leases/

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["DAL", "UAL", "AAL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_zmijewski_score().xs("Zmijewski Score", level=1)
        ```

        Which returns:

        |     |   2021 |   2022 |   2023 |    2024 |    2025 |
        |:----|-------:|-------:|-------:|--------:|--------:|
        | AAL | 2.1018 | 1.8402 | 1.7502 |  1.6446 |  1.6755 |
        | DAL | 1.017  | 0.7425 | 0.2026 | -0.0177 | -0.3885 |
        | UAL | 1.0493 | 0.7082 | 0.4288 |  0.1763 |  0.0073 |
        """
        # The score was estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        zmijewski_score = {}

        current_assets = self._balance_sheet_statement.loc[:, "Total Current Assets", :]
        current_liabilities = self._balance_sheet_statement.loc[
            :, "Total Current Liabilities", :
        ]
        total_assets = self._balance_sheet_statement.loc[:, "Total Assets", :]
        total_liabilities = self._balance_sheet_statement.loc[:, "Total Liabilities", :]
        net_income = trailing_sum(
            self._income_statement.loc[:, "Net Income", :], trailing
        )

        zmijewski_score["Net Income to Total Assets"] = (
            ohlson_model.get_net_income_to_total_assets_ratio(
                net_income=net_income,
                total_assets=total_assets,
            )
        )

        zmijewski_score["Total Liabilities to Total Assets"] = (
            ohlson_model.get_total_liabilities_to_total_assets_ratio(
                total_liabilities=total_liabilities,
                total_assets=total_assets,
            )
        )

        zmijewski_score["Current Assets to Current Liabilities"] = (
            zmijewski_model.get_current_assets_to_current_liabilities_ratio(
                current_assets=current_assets,
                current_liabilities=current_liabilities,
            )
        )

        zmijewski_score["Zmijewski Score"] = zmijewski_model.get_zmijewski_score(
            net_income_to_total_assets_ratio=zmijewski_score[
                "Net Income to Total Assets"
            ],
            total_liabilities_to_total_assets_ratio=zmijewski_score[
                "Total Liabilities to Total Assets"
            ],
            current_assets_to_current_liabilities_ratio=zmijewski_score[
                "Current Assets to Current Liabilities"
            ],
        )

        zmijewski_score["Zmijewski Bankruptcy Probability"] = (
            zmijewski_model.get_zmijewski_bankruptcy_probability(
                zmijewski_score=zmijewski_score["Zmijewski Score"],
            )
        )

        zmijewski_results = self._finalize_components(
            zmijewski_score,
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

        if zone and not growth and not standardize:
            zmijewski_results = add_score_zone(
                zmijewski_results, "Zmijewski Score", [0.0], ["Safe", "Distress"]
            )

        self._warn_financial_companies("Zmijewski Score")

        return zmijewski_results

    @handle_errors
    def get_springate_score(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        zone: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculates the Springate Score, a financial metric used to predict the likelihood of a
        company going bankrupt.

        The Springate Score asks whether a company's accounts resemble those of companies that failed, so that a
        lender, supplier or investor can tell which companies to examine more closely. Springate (1978) followed
        the multiple discriminant analysis of the Altman Z-Score (Altman, 1968): from a list of candidate ratios
        he kept the four that together best separated failed from surviving companies, and weighed them into one
        score. He estimated it on a small sample of Canadian companies, so the coefficients and the cut-off carry
        the accounting and the economy of Canada in the 1970s.

        The formula for the Springate Score is as follows:

        - Working Capital to Total Assets = Working Capital / Total Assets
        - EBIT to Total Assets = EBIT / Total Assets
        - EBT to Current Liabilities = Earnings Before Taxes / Total Current Liabilities
        - Sales to Total Assets = Sales / Total Assets
        - Springate Score = 1.03 * Working Capital to Total Assets + 3.07 * EBIT to Total Assets +
          0.66 * EBT to Current Liabilities + 0.4 * Sales to Total Assets

        Where Working Capital is the Total Current Assets minus the Total Current Liabilities, Total Assets the
        total of the balance sheet, both at the end of the period, EBIT the reported Operating Income, Earnings
        Before Taxes the Income Before Tax and Sales the Revenue of the income statement. On quarterly data the
        income statement items are summed over the trailing four quarters, as the score was estimated on yearly
        statements, while the balances stay those of the statement date.

        Springate (1978) classifies a company with a score below 0.862 as failing and one from 0.862 up as
        sound. There is no grey zone as in the Altman Z-Score, so a company just above the cut-off counts as
        safe, and a score close to it in either direction says little: the trend over several years and the
        terms that drive it tell more than one crossing. Operating profitability carries the largest weight, and
        the pre-tax profit over the current liabilities adds whether the earnings after interest cover the
        obligations due within a year. Compare it with the company's own history, with peers in the same
        industry and with the Altman Z-Score and the Grover Score, which weigh similar ratios.

        The sales to total assets term rewards asset turnover, so a retailer or distributor that turns its assets
        quickly scores higher than a utility or a property company with the same profitability and liquidity,
        without being safer. Banks and insurers have no working capital in the sense of the model and fall
        outside it. Since IFRS 16 and ASC 842 brought leases onto the balance sheet, the right-of-use assets raise
        the total assets and the current lease liabilities lower the working capital, so lease-heavy companies
        score lower than the companies it was estimated on without being closer to failure.

        A warning names the banks, insurers, brokers and lenders among the tickers: those whose company profile
        puts them in such an industry, or that report no cost of goods sold in most periods.

        Also known as: Springate Score, S-Score.

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods the flows are summed over; the balances
                are those at the end of the period, the statement-date figures the score was estimated on.
                The window counts calendar periods, so a period without a report makes it NaN. Defaults to
                None, which is 4 on quarterly data (a trailing twelve months), as the score was estimated
                on yearly statements.
            zone (bool, optional): Whether to add a "Zone" row per ticker: "Distress" below Springate's cut-off
                of 0.862, "Safe" from it. Not with growth or standardize. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the Springate Score and its components.

        Notes:
        - As with the Altman Z-Score, Piotroski F-Score, Beneish M-Score, Ohlson O-Score and
        Zmijewski Score, this is a probabilistic, not a definitive, indicator and should be
        combined with further fundamental analysis.
        - EBIT is the reported Operating Income, as in the Altman Z-Score calculation elsewhere
        in this module.

        References:
        - Springate, Gordon L.V. "Predicting the Possibility of Failure in a Canadian Firm."
        Unpublished M.B.A. Research Project, Simon Fraser University, 1978.
        - Altman, E. I. (1968). Financial Ratios, Discriminant Analysis and the Prediction of Corporate
        Bankruptcy. The Journal of Finance, 23(4), 589-609. https://doi.org/10.1111/j.1540-6261.1968.tb00843.x
        - IFRS Foundation, IFRS 16 Leases: https://www.ifrs.org/issued-standards/list-of-standards/ifrs-16-leases/

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["M", "KSS", "GAP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_springate_score().xs("Springate Score", level=1)
        ```

        Which returns:

        |     |   2021 |   2022 |   2023 |   2024 |
        |:----|-------:|-------:|-------:|-------:|
        | GAP | 0.8575 | 0.6249 | 0.9346 | 1.1942 |
        | KSS | 1.2226 | 0.5896 | 0.809  | 0.6373 |
        | M   | 1.2937 | 1.1721 | 0.7495 | 0.9653 |
        """
        # The score was estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        springate_score = {}

        current_assets = self._balance_sheet_statement.loc[:, "Total Current Assets", :]
        current_liabilities = self._balance_sheet_statement.loc[
            :, "Total Current Liabilities", :
        ]
        total_assets = self._balance_sheet_statement.loc[:, "Total Assets", :]
        income_before_tax = trailing_sum(
            self._income_statement.loc[:, "Income Before Tax", :], trailing
        )
        revenue = trailing_sum(self._income_statement.loc[:, "Revenue", :], trailing)

        working_capital = liquidity_model.get_working_capital(
            current_assets,
            current_liabilities,
        )

        springate_score["Working Capital to Total Assets"] = (
            altman_model.get_working_capital_to_total_assets_ratio(
                working_capital=working_capital,
                total_assets=total_assets,
            )
        )

        springate_score["EBIT to Total Assets"] = (
            grover_model.get_ebit_to_total_assets_ratio(
                ebit=self._earnings_before_interest_and_taxes(trailing),
                total_assets=total_assets,
            )
        )

        springate_score["EBT to Current Liabilities"] = (
            springate_model.get_ebt_to_current_liabilities_ratio(
                ebt=income_before_tax,
                current_liabilities=current_liabilities,
            )
        )

        springate_score["Sales to Total Assets"] = (
            altman_model.get_sales_to_total_assets_ratio(
                sales=revenue,
                total_assets=total_assets,
            )
        )

        springate_score["Springate Score"] = springate_model.get_springate_score(
            working_capital_to_total_assets_ratio=springate_score[
                "Working Capital to Total Assets"
            ],
            ebit_to_total_assets_ratio=springate_score["EBIT to Total Assets"],
            ebt_to_current_liabilities_ratio=springate_score[
                "EBT to Current Liabilities"
            ],
            sales_to_total_assets_ratio=springate_score["Sales to Total Assets"],
        )

        springate_results = self._finalize_components(
            springate_score,
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

        if zone and not growth and not standardize:
            springate_results = add_score_zone(
                springate_results, "Springate Score", [0.862], ["Distress", "Safe"]
            )

        self._warn_financial_companies("Springate Score")

        return springate_results

    @handle_errors
    def get_grover_score(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculates the Grover Score, a financial metric used to predict the likelihood of a
        company going bankrupt.

        The Grover Score asks whether a company's accounts resemble those of companies that went bankrupt, so
        that a lender, supplier or investor knows which companies deserve a closer look at their solvency. Grover
        (2003) built it by estimating the coefficients of a reduced form of the Altman Z-Score again and adding a
        return on assets term. Its sample paired each of Altman's original bankrupt firms with a matched
        non-bankrupt firm from the same industry and year, so it rests on the same population of listed US
        manufacturers that Altman (1968) used.

        The formula for the Grover Score is as follows:

        - Working Capital to Total Assets = Working Capital / Total Assets
        - EBIT to Total Assets = EBIT / Total Assets
        - Return on Assets = Net Income / Total Assets
        - Grover Score = 1.65 * Working Capital to Total Assets + 3.404 * EBIT to Total Assets -
          0.016 * Return on Assets + 0.057

        Where Working Capital is the Total Current Assets minus the Total Current Liabilities and Total Assets the
        total of the balance sheet, both at the end of the period, EBIT the reported Operating Income and Net
        Income the bottom line of the income statement. On quarterly data the EBIT and the Net Income are summed
        over the trailing four quarters, as the coefficients were estimated on yearly statements, while the
        balances stay those of the statement date.

        Grover (2003) treats a score of -0.02 or lower as the profile of a company headed for bankruptcy, and the higher
        the score, the further the company is from that profile. Of the three terms the operating return on assets carries
        by far the largest weight, so the score mostly measures how much operating profit the assets earn, with liquidity
        second. The weight on the return on assets is small and negative, so at the same operating profit a higher net
        income lowers the score slightly, and the net income hardly moves it at all: interest, taxes and one-off items
        below the operating line leave the score almost unchanged. The score is best compared with the company's own
        history and with peers in the same industry, and next to the Altman Z-Score and the Springate Score, which weigh
        similar ratios.

        The score misleads where the balance sheet differs from that of a manufacturer. Banks and insurers have no
        meaningful working capital, and companies that collect cash before they deliver, such as retailers and
        subscription businesses, run a negative working capital without any distress. Since IFRS 16 and ASC 842
        brought leases onto the balance sheet, the right-of-use assets raise the total assets and the current lease
        liabilities lower the working capital of lease-heavy companies, both of which lower the score compared with
        the companies it was estimated on. The score uses no market data, so it reacts only when the accounts are
        published, and it says nothing about how close a company is to its debt maturities or covenants.

        A warning names the banks, insurers, brokers and lenders among the tickers: those whose company profile
        puts them in such an industry, or that report no cost of goods sold in most periods.

        Also known as: Grover Score, Grover G-Score.

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods the flows are summed over; the balances
                are those at the end of the period, the statement-date figures the score was estimated on.
                The window counts calendar periods, so a period without a report makes it NaN. Defaults to
                None, which is 4 on quarterly data (a trailing twelve months), as the score was estimated
                on yearly statements.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the Grover Score and its components.

        Notes:
        - As with the Altman Z-Score, Springate Score, Ohlson O-Score and Zmijewski Score,
        this is a probabilistic, not a definitive, indicator and should be combined with
        further fundamental analysis.
        - EBIT is the reported Operating Income, as in the Altman Z-Score calculation elsewhere
        in this module. Return on
        Assets uses the point-in-time Total Assets balance (not averaged), matching the
        original Grover specification.

        References:
        - Grover, Jeffrey S. "Validating the Grover Bankruptcy Model." Doctoral dissertation,
        University of North Texas, 2003.
        - Altman, E. I. (1968). Financial Ratios, Discriminant Analysis and the Prediction of Corporate
        Bankruptcy. The Journal of Finance, 23(4), 589-609. https://doi.org/10.1111/j.1540-6261.1968.tb00843.x
        - IFRS Foundation, IFRS 16 Leases: https://www.ifrs.org/issued-standards/list-of-standards/ifrs-16-leases/

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["F", "GM", "STLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_grover_score().xs("Grover Score", level=1)
        ```

        Which returns:

        |      |   2021 |   2022 |   2023 |   2024 |    2025 |
        |:-----|-------:|-------:|-------:|-------:|--------:|
        | F    | 0.2398 | 0.2688 | 0.2442 | 0.2194 |  0.1363 |
        | GM   | 0.2379 | 0.2474 | 0.2157 | 0.2846 |  0.1825 |
        | STLA | 0.477  | 0.5941 | 0.5796 | 0.2001 | -0.3018 |
        """
        # The score was estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        grover_score = {}

        current_assets = self._balance_sheet_statement.loc[:, "Total Current Assets", :]
        current_liabilities = self._balance_sheet_statement.loc[
            :, "Total Current Liabilities", :
        ]
        total_assets = self._balance_sheet_statement.loc[:, "Total Assets", :]
        net_income = trailing_sum(
            self._income_statement.loc[:, "Net Income", :], trailing
        )

        working_capital = liquidity_model.get_working_capital(
            current_assets,
            current_liabilities,
        )

        grover_score["Working Capital to Total Assets"] = (
            altman_model.get_working_capital_to_total_assets_ratio(
                working_capital=working_capital,
                total_assets=total_assets,
            )
        )

        grover_score["EBIT to Total Assets"] = (
            grover_model.get_ebit_to_total_assets_ratio(
                ebit=self._earnings_before_interest_and_taxes(trailing),
                total_assets=total_assets,
            )
        )

        grover_score["Return on Assets"] = grover_model.get_return_on_assets_ratio(
            net_income=net_income,
            total_assets=total_assets,
        )

        grover_score["Grover Score"] = grover_model.get_grover_score(
            working_capital_to_total_assets_ratio=grover_score[
                "Working Capital to Total Assets"
            ],
            ebit_to_total_assets_ratio=grover_score["EBIT to Total Assets"],
            return_on_assets_ratio=grover_score["Return on Assets"],
        )

        self._warn_financial_companies("Grover Score")

        return self._finalize_components(
            grover_score,
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_errors
    def get_fulmer_h_score(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculates the Fulmer H-Score, a financial metric used to predict the likelihood of a
        company going bankrupt.

        The Fulmer H-Score asks whether a small company's accounts resemble those of small companies that failed,
        the question a bank asks before it lends to a business without listed shares or rated debt. Fulmer, Moon,
        Gavin and Erwin (1984) estimated it on a matched-pair sample of small failed and non-failed US companies,
        where the Altman Z-Score (Altman, 1968) rests on larger listed manufacturers: with stepwise multiple
        discriminant analysis they kept the nine ratios that together separated the two groups best, covering
        accumulated and current profitability, asset turnover, cash flow, leverage, size and interest cover.

        The formula for the Fulmer H-Score is as follows:

        - V_1 = Retained Earnings / Total Assets
        - V_2 = Revenue / Total Assets
        - V_3 = Income Before Tax / Total Equity
        - V_4 = Operating Cash Flow / Total Liabilities
        - V_5 = Total Debt / Total Assets
        - V_6 = Total Current Liabilities / Total Assets
        - V_7 = ln(Total Assets - Goodwill and Intangible Assets)
        - V_8 = (Total Current Assets - Total Current Liabilities) / Total Liabilities
        - V_9 = ln(EBIT / Interest Expense)
        - H Score = 5.528 * V_1 + 0.212 * V_2 + 0.073 * V_3 + 1.270 * V_4 - 0.120 * V_5 + 2.335 * V_6 +
          0.575 * V_7 + 1.083 * V_8 + 0.894 * V_9 - 6.075

        Where Retained Earnings, Total Assets, Total Equity, Total Debt, Total Liabilities,
        Total Current Assets, Total Current Liabilities and Goodwill and Intangible Assets the balances at the end
        of the period, Revenue, Income Before Tax (the earnings before taxes), EBIT (the reported Operating
        Income) and Interest Expense items of the income statement and Operating Cash Flow the cash flow from
        operations of the cash flow statement. On quarterly data the flows are summed over the trailing four
        quarters, as the score was estimated on yearly statements.

        Fulmer et al. (1984) classify a company with an H-Score below 0 as failing and one above 0 as sound. Of
        the ratios, the retained earnings over the total assets have the largest coefficient, so the score rewards
        a company that has built up profits over the years more than one that had a single good year. The weights
        are those that separated the sample best together, not each a sign of health on its own: the coefficient
        on the current liabilities over the total assets is positive, so more short-term obligations raise the
        score, and the one on the debt is negative but small. Compare it with the company's own
        history and with peers of a similar size, and read it next to the Altman Z-Score and the Springate Score.

        The size term is where it misleads most. It takes the logarithm of the tangible total assets in the
        currency units of the statements, so the score rises with the size of the company and with the unit it
        reports in: a large listed company scores far above zero whatever its health. The score is meant for the
        small companies it was estimated on and compares only across companies of a similar size reporting in the
        same currency. The interest cover
        enters as a logarithm, which has no value when the operating income is negative or the company reports no
        interest, so the score is missing in exactly the years a company makes an operating loss. Goodwill and
        intangible assets are left out of the size term, so a company that grew by acquisitions looks smaller
        than its total assets suggest, and since IFRS 16 and ASC 842 the right-of-use assets and lease
        liabilities of lease-heavy companies move several of the ratios away from those of the sample.

        Also known as: Fulmer H-Score, H factor.

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods the flows are summed over; the balances
                are those at the end of the period, the statement-date figures the score was estimated on.
                The window counts calendar periods, so a period without a report makes it NaN. Defaults to
                None, which is 4 on quarterly data (a trailing twelve months), as the score was estimated
                on yearly statements.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the Fulmer H-Score and its components.

        Notes:
        - With trailing, the flows are summed over the trailing periods and the balance sheet items
          are those at the end of the period, the statement-date balances the score was estimated on.
        - Because V7 and V9 involve a natural logarithm, periods where Tangible Total Assets
        is zero or negative, where EBIT and Interest Expense do not share the same sign, or
        where the company reports no Interest Expense at all, will produce NaN and therefore
        no H-Score for that period. This is a structural limitation of the log-linear Fulmer
        specification, not a bug — the same kind of limitation documented for the Graham
        Number elsewhere in this toolkit.
        - Because V7 uses an un-normalized dollar figure, the H-Score is sensitive to the
        absolute scale of a company's total assets; treat results for very large companies
        (far outside the small-firm sample the model was calibrated on) with additional
        caution.
        - EBIT is the reported Operating Income, as in the Altman Z-Score calculation elsewhere
        in this module.
        - As with the Altman Z-Score, Springate Score and Grover Score, this is a
        probabilistic, not a definitive, indicator and should be combined with further
        fundamental analysis.

        References:
        - Fulmer, John G., James E. Moon, Thomas A. Gavin, and Michael J. Erwin. "A
        Bankruptcy Classification Model for Small Firms." Journal of Commercial Bank
        Lending, Vol. 66, No. 11, 1984, pp. 25-37.
        - Altman, E. I. (1968). Financial Ratios, Discriminant Analysis and the Prediction of Corporate
        Bankruptcy. The Journal of Finance, 23(4), 589-609. https://doi.org/10.1111/j.1540-6261.1968.tb00843.x
        - IFRS Foundation, IFRS 16 Leases: https://www.ifrs.org/issued-standards/list-of-standards/ifrs-16-leases/

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["DIS", "FOXA", "CMCSA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_fulmer_h_score().xs("Fulmer H-Score", level=1)
        ```

        Which returns:

        |       |    2021 |    2022 |    2023 |    2024 |    2025 |
        |:------|--------:|--------:|--------:|--------:|--------:|
        | CMCSA | 11.6317 | 11.6248 | 11.7028 | 11.8104 | 11.9431 |
        | DIS   | 10.8945 | 11.5241 | 12.0105 | 12.4096 | 12.7101 |
        | FOXA  | 10.9776 | 11.0388 | 10.9996 | 11.0274 | 11.8441 |
        """
        # The score was estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        fulmer_h_score = {}

        current_assets = self._balance_sheet_statement.loc[:, "Total Current Assets", :]
        current_liabilities = self._balance_sheet_statement.loc[
            :, "Total Current Liabilities", :
        ]
        total_assets = self._balance_sheet_statement.loc[:, "Total Assets", :]
        total_liabilities = self._balance_sheet_statement.loc[:, "Total Liabilities", :]
        total_debt = self._balance_sheet_statement.loc[:, "Total Debt", :]
        total_equity = self._balance_sheet_statement.loc[:, "Total Equity", :]
        retained_earnings = self._balance_sheet_statement.loc[:, "Retained Earnings", :]
        goodwill_and_intangible_assets = get_goodwill_and_intangible_assets(
            self._balance_sheet_statement
        )
        revenue = trailing_sum(self._income_statement.loc[:, "Revenue", :], trailing)
        income_before_tax = trailing_sum(
            self._income_statement.loc[:, "Income Before Tax", :], trailing
        )
        interest_expense = trailing_sum(
            self._income_statement.loc[:, "Interest Expense", :], trailing
        )
        operating_cash_flow = trailing_sum(
            self._cash_flow_statement.loc[:, "Operating Cash Flow", :], trailing
        )

        working_capital = liquidity_model.get_working_capital(
            current_assets,
            current_liabilities,
        )
        ebit = self._earnings_before_interest_and_taxes(trailing)
        tangible_total_assets = fulmer_model.get_tangible_total_assets(
            total_assets=total_assets,
            goodwill_and_intangible_assets=goodwill_and_intangible_assets,
        )

        fulmer_h_score["Retained Earnings to Total Assets"] = (
            altman_model.get_retained_earnings_to_total_assets_ratio(
                retained_earnings=retained_earnings,
                total_assets=total_assets,
            )
        )

        fulmer_h_score["Sales to Total Assets"] = (
            altman_model.get_sales_to_total_assets_ratio(
                sales=revenue,
                total_assets=total_assets,
            )
        )

        fulmer_h_score["EBT to Total Equity"] = fulmer_model.get_ebt_to_equity_ratio(
            ebt=income_before_tax,
            total_equity=total_equity,
        )

        fulmer_h_score["Cash Flow to Total Liabilities"] = (
            fulmer_model.get_cash_flow_to_total_liabilities_ratio(
                cash_flow=operating_cash_flow,
                total_liabilities=total_liabilities,
            )
        )

        fulmer_h_score["Debt to Total Assets"] = (
            fulmer_model.get_debt_to_total_assets_ratio(
                total_debt=total_debt,
                total_assets=total_assets,
            )
        )

        fulmer_h_score["Current Liabilities to Total Assets"] = (
            fulmer_model.get_current_liabilities_to_total_assets_ratio(
                current_liabilities=current_liabilities,
                total_assets=total_assets,
            )
        )

        fulmer_h_score["Log of Tangible Total Assets"] = (
            fulmer_model.get_log_of_tangible_total_assets(
                tangible_total_assets=tangible_total_assets,
            )
        )

        fulmer_h_score["Working Capital to Total Liabilities"] = (
            fulmer_model.get_working_capital_to_total_liabilities_ratio(
                working_capital=working_capital,
                total_liabilities=total_liabilities,
            )
        )

        fulmer_h_score["Log of EBIT to Interest Expense"] = (
            fulmer_model.get_log_of_ebit_to_interest_expense_ratio(
                ebit=ebit,
                interest_expense=interest_expense,
            )
        )

        fulmer_h_score["Fulmer H-Score"] = fulmer_model.get_fulmer_h_score(
            retained_earnings_to_total_assets_ratio=fulmer_h_score[
                "Retained Earnings to Total Assets"
            ],
            sales_to_total_assets_ratio=fulmer_h_score["Sales to Total Assets"],
            ebt_to_equity_ratio=fulmer_h_score["EBT to Total Equity"],
            cash_flow_to_total_liabilities_ratio=fulmer_h_score[
                "Cash Flow to Total Liabilities"
            ],
            debt_to_total_assets_ratio=fulmer_h_score["Debt to Total Assets"],
            current_liabilities_to_total_assets_ratio=fulmer_h_score[
                "Current Liabilities to Total Assets"
            ],
            log_of_tangible_total_assets=fulmer_h_score["Log of Tangible Total Assets"],
            working_capital_to_total_liabilities_ratio=fulmer_h_score[
                "Working Capital to Total Liabilities"
            ],
            log_of_ebit_to_interest_expense_ratio=fulmer_h_score[
                "Log of EBIT to Interest Expense"
            ],
        )

        return self._finalize_components(
            fulmer_h_score,
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_errors
    def get_taffler_z_score(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        zone: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculates the Taffler z-score, a discriminant model of financial distress estimated on
        UK listed industrial companies (Taffler, 1983).

        The Taffler z-score asks whether a company's financial profile resembles that of companies that failed,
        for lenders, auditors and investors who want to know which companies are at risk of failure within the
        next year. Taffler (1983) estimated it with discriminant analysis on UK industrial companies listed on the
        London Stock Exchange: he computed a long list of ratios for samples of failed and solvent manufacturing
        and construction companies and kept the four that together separated the two groups best. They measure
        profitability, the working capital position, financial risk and liquidity (Agarwal and Taffler, 2007).

        The formula for the Taffler z-score is as follows:

        - X_1 = Income Before Tax / Total Current Liabilities
        - X_2 = Total Current Assets / Total Liabilities
        - X_3 = Total Current Liabilities / Total Assets
        - Daily Operating Expenses = (Revenue - Income Before Tax - Depreciation and Amortization) / Days
        - X_4 = (Total Current Assets - Inventory - Total Current Liabilities) / Daily Operating Expenses
        - Taffler Z = 3.20 + 12.18 * X_1 + 2.50 * X_2 - 10.68 * X_3 + 0.029 * X_4

        Where $$X_1$$ is the Profit Before Tax to Current Liabilities, $$X_2$$ the Current Assets to Total Liabilities,
        $$X_3$$ the Current Liabilities to Total Assets, $$X_4$$ the No-Credit Interval in days (how long the quick assets
        less the current liabilities would pay the operating expenses without new credit) and Days the days the
        flows cover. Income Before Tax, Revenue and Depreciation and
        Amortization come from the income statement, summed over the trailing four quarters on quarterly data,
        and the balances are those of the balance sheet at the end of the period.

        A score below zero puts a company in the at risk region, with a financial profile like that of companies
        that failed, and the more negative the score, the more it resembles them; a score above zero is a solvent
        profile (Agarwal and Taffler, 2007). Profitability carries about half of the discriminating power, so a
        loss year pulls the score down sharply. Read it as a trend and against peers, and next to the Altman
        Z-Score, which answers the same question for US companies.

        A negative score is a warning, not a forecast of failure. Agarwal and Taffler (2007) find that most
        companies that failed had a negative score in their last accounts, yet many more companies have a
        negative score than fail, so the chance that a given company at risk fails within the year stays small.
        The model was estimated on industrial companies only, with separate models for retailers and service
        companies, so it is not meant for banks and insurers and is less reliable for retailers, software or
        service companies. A company with little inventory and current liabilities that are customer
        prepayments, such as a subscription business, shows a low or negative no-credit interval without being
        short of cash. Since IFRS 16 put lease liabilities on the balance sheet, lease-heavy companies carry more
        current liabilities than the companies of the sample did, which lowers $$X_1$$ and raises $$X_3$$, and both lower
        the score.

        A warning names the banks, insurers, brokers and lenders among the tickers: those whose company profile
        puts them in such an industry, or that report no cost of goods sold in most periods.

        Also known as: Taffler Z-Score, UK z-score.

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The trailing period to use for the calculation: flows are
                summed over it and balances are those at the end of the period, the statement-date
                balances of the paper. The window counts calendar periods, so a period without a
                report makes it NaN. Defaults to None, which is 4 on quarterly data (a trailing twelve
                months), as the score was estimated on yearly statements.
            zone (bool, optional): Whether to add a "Zone" row per ticker: "Distress" below zero (Taffler's at
                risk profile), "Safe" from it. Not with growth or standardize. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the Taffler z-score and its components.

        Notes:
        - The No-Credit Interval is in days. The days are those the flows cover: 365 a year, a quarter of
        that for a quarter, times the number of trailing periods.
        - Quick assets are the Total Current Assets less Inventory, and the Depreciation and Amortization
        stands in for the depreciation of the paper's daily operating expenses.
        - Agarwal and Taffler (2007, Table 1) attribute 53% of the discriminating power to X1, 13% to X2, 18%
        to X3 and 16% to X4. The coefficients were estimated on UK industrial companies, so the model is not
        meant for financial companies and is best read as a trend for companies elsewhere.
        - As with the Altman Z-Score and the other scores in this module, this is a probabilistic, not a
        definitive, indicator and should be combined with further fundamental analysis.

        References:
        - Taffler, R. J. (1983). The Assessment of Company Solvency and Performance Using a Statistical
        Model. Accounting and Business Research, 13(52), 295-308.
        - Agarwal, V. and Taffler, R. J. (2007). Twenty-Five Years of the Taffler z-Score Model: Does It
        Really Have Predictive Ability? Accounting and Business Research, 37(4), 285-300.
        - IFRS Foundation, IFRS 16 Leases: https://www.ifrs.org/issued-standards/list-of-standards/ifrs-16-leases/

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["M", "KSS", "GAP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_taffler_z_score().xs("Taffler Z-Score", level=1)
        ```

        Which returns:

        |     |     2020 |   2021 |    2022 |   2023 |   2024 |
        |:----|---------:|-------:|--------:|-------:|-------:|
        | GAP |  -2.1624 | 0.7496 |  0.1718 | 3.1604 | 5.9418 |
        | KSS |   0.4845 | 5.7852 | -0.0302 | 2.4432 | 0.1935 |
        | M   | -11.3244 | 3.8969 |  3.4676 | 0.2883 | 2.4301 |
        """
        # The score was estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        taffler_score = {}

        def balance_item(item: str) -> pd.DataFrame:
            """A balance sheet item at the end of the period."""
            return self._balance_sheet_statement.loc[:, item, :]

        def income_item(item: str) -> pd.DataFrame:
            """An income statement item, summed over the trailing periods when given."""
            return trailing_sum(self._income_statement.loc[:, item, :], trailing)

        current_assets = balance_item("Total Current Assets")
        current_liabilities = balance_item("Total Current Liabilities")
        income_before_tax = income_item("Income Before Tax")

        taffler_score["Profit Before Tax to Current Liabilities"] = (
            taffler_model.get_profit_before_tax_to_current_liabilities_ratio(
                profit_before_tax=income_before_tax,
                current_liabilities=current_liabilities,
            )
        )

        taffler_score["Current Assets to Total Liabilities"] = (
            taffler_model.get_current_assets_to_total_liabilities_ratio(
                current_assets=current_assets,
                total_liabilities=balance_item("Total Liabilities"),
            )
        )

        taffler_score["Current Liabilities to Total Assets"] = (
            fulmer_model.get_current_liabilities_to_total_assets_ratio(
                current_liabilities=current_liabilities,
                total_assets=balance_item("Total Assets"),
            )
        )

        # The paper spreads a year of operating expenses over 365 days, so the days follow the
        # length of the flows: a quarter of a year per quarter, times the trailing periods.
        taffler_score["No-Credit Interval"] = taffler_model.get_no_credit_interval(
            quick_assets=current_assets - balance_item("Inventory"),
            current_liabilities=current_liabilities,
            sales=income_item("Revenue"),
            profit_before_tax=income_before_tax,
            depreciation=income_item("Depreciation and Amortization"),
            days=(365 / 4 if self._quarterly else 365) * (trailing or 1),
        )

        taffler_score["Taffler Z-Score"] = taffler_model.get_taffler_z_score(
            profit_before_tax_to_current_liabilities_ratio=taffler_score[
                "Profit Before Tax to Current Liabilities"
            ],
            current_assets_to_total_liabilities_ratio=taffler_score[
                "Current Assets to Total Liabilities"
            ],
            current_liabilities_to_total_assets_ratio=taffler_score[
                "Current Liabilities to Total Assets"
            ],
            no_credit_interval=taffler_score["No-Credit Interval"],
        )

        taffler_results = self._finalize_components(
            taffler_score,
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

        if zone and not growth and not standardize:
            taffler_results = add_score_zone(
                taffler_results, "Taffler Z-Score", [0.0], ["Distress", "Safe"]
            )

        self._warn_financial_companies("Taffler Z-Score")

        return taffler_results

    def _period_risk_free_rate(self, columns: pd.PeriodIndex) -> pd.Series:
        """The risk free rate of every statement period."""
        risk_free = self._risk_free_rate_data[
            "quarterly" if self._quarterly else "yearly"
        ]["Adj Close"]
        risk_free.index = risk_free.index.asfreq(
            self._balance_sheet_statement.columns.freq
        )
        return risk_free.reindex(columns)

    @handle_errors
    @transform_result
    def get_merton_distance_to_default(
        self,
        method: Literal[
            "merton", "iterative", "naive", "black_cox", "creditgrades"
        ] = "merton",
        time_horizon: float = 1.0,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the distance to default and probability of default with the Merton (1974)
        structural credit model.

        The Merton model is a structural credit model: it sees the equity of a company as a call option on its
        assets with the face value of its debt as strike price (Merton, 1974). At the horizon the shareholders
        receive what the assets are worth beyond the debt, and the company defaults when the assets are worth less
        than the debt. The market value and the volatility of the assets cannot be observed, but they can be solved
        from those of the shares, which react to news every day, long before a rating changes.

        The distance to default is the number of standard deviations by which the asset value is expected to lie
        above the default point at the horizon, and the probability of default the chance that it ends below it.
        The default point is the short-term debt plus half of the long-term debt, the convention of Moody's KMV
        (Crosbie and Bohn, 2003), as debt that is not yet due gives a company room to continue for a while with
        assets below its total liabilities.

        The Merton Distance to Default solves the two equations of the model on the last day of the period for the
        asset value and the asset volatility, and gives the distance to default, the risk-neutral probability of
        default, the value and the credit spread of the debt, the recovery rate and the expected loss.

        The formula for the Merton Distance to Default first solves the asset value V and the asset volatility
        $$sigma_V$$ from the market value of the equity E and its volatility $$sigma_E$$, with D the default point, r the
        risk free rate, T the horizon in years and N the standard normal cumulative distribution function:

        - E = V * N(d_1) - D * exp(-r * T) * N(d_2)
        - sigma_E * E = N(d_1) * sigma_V * V
        - d_1 = (ln(V / D) + (r + sigma_V^2 / 2) * T) / (sigma_V * sqrt(T))
        - d_2 = d_1 - sigma_V * sqrt(T)

        With V and $$sigma_V$$, the distance to default counts the standard deviations between the expected asset value
        at the horizon and the default point, and the probability of default is the chance of ending below it:

        - Distance to Default = (ln(V / D) + (r - sigma_V^2 / 2) * T) / (sigma_V * sqrt(T))
        - Probability of Default = N(-Distance to Default)

        The debt is a risk-free bond with face value D less a put on the assets, so its value is what the assets are
        worth beyond the equity, and its credit spread is the yield it pays over the risk free rate, both
        continuously compounded:

        - Debt Value = V - E
        - Credit Spread = -ln(Debt Value / D) / T - r

        The Recovery Rate is the average asset value below the default point at the horizon as a share of that
        point, and the Expected Loss the probability of default times the share of the default point lost:

        - Recovery Rate = V * exp(r * T) * N(-d_1) / (D * N(-d_2))
        - Expected Loss = Probability of Default * (1 - Recovery Rate)

        A larger distance to default means a safer company. The probability is risk-neutral, and the credit spread of
        a one-year horizon is close to zero for all but the riskiest companies, well below the spreads their bonds
        trade at.

        The Iterative Distance to Default is the procedure of Moody's KMV (Crosbie and Bohn, 2003) as Vassalou and
        Xing (2004) apply it. Instead of solving the two equations on one day, it solves the asset value of every day
        of the past year from that day's market value of the equity, estimates the asset volatility from those
        asset values and repeats both steps until the volatility settles. It uses the assets' own expected return,
        so its probability of default is an actual rather than a risk-neutral one; Vassalou and Xing used it to show
        that default risk is priced in equity returns.

        The formula for the Iterative Distance to Default starts from the asset value $$V_t$$ of every day t of the past
        year, solved from that day's market value of the equity $$E_t$$ with the current estimate of the asset
        volatility $$sigma_V$$, with D the default point, r the risk free rate of that day, T the horizon in years and
        N the standard normal cumulative distribution function:

        - E_t = V_t * N(d_1) - D * exp(-r * T) * N(d_2)
        - d_1 = (ln(V_t / D) + (r + sigma_V^2 / 2) * T) / (sigma_V * sqrt(T))
        - d_2 = d_1 - sigma_V * sqrt(T)

        The asset volatility is then re-estimated from the daily log returns of those asset values, annualized
        over 252 trading days, and both steps repeat until it changes by less than 0.0001; the drift $$mu$$ of the
        assets is their annualized mean log return plus half their variance:

        - sigma_V = sqrt(252) * std(ln(V_t / V_{t-1}))
        - mu = 252 * mean(ln(V_t / V_{t-1})) + sigma_V^2 / 2

        The distance to default uses that drift in place of the risk free rate, with V the asset value of the last
        day:

        - Distance to Default = (ln(V / D) + (mu - sigma_V^2 / 2) * T) / (sigma_V * sqrt(T))
        - Probability of Default = N(-Distance to Default)

        A larger distance to default means a safer company. As the drift is the past year's return of the assets,
        the probability rises after a year of losses and falls after a year of gains.

        The Naive Distance to Default of Bharath and Shumway (2008) solves no equations: it takes the market value of
        the equity plus the face value of the debt as the asset value, and a weighted average of the equity
        volatility and a debt volatility derived from it as the asset volatility. In their paper it forecasts
        default as well as the solved model, which suggests that the value of the Merton model lies in the form of
        its distance to default rather than in solving its equations.

        The formula for the Naive Distance to Default takes the market value of the equity E plus the default point
        F as the asset value, and five percentage points plus a quarter of the equity volatility $$sigma_E$$ as the
        volatility of the debt:

        - Asset Value = E + F
        - Debt Volatility = 0.05 + 0.25 * sigma_E

        The asset volatility weighs the equity and the debt volatility by their shares of the asset value:

        - Asset Volatility = E / (E + F) * sigma_E + F / (E + F) * Debt Volatility

        The distance to default takes the stock's return over the past year $$mu$$ as the expected return of the
        assets, with T the horizon in years and N the standard normal cumulative distribution function:

        - Distance to Default = (ln((E + F) / F) + (mu - Asset Volatility^2 / 2) * T) / (Asset Volatility * sqrt(T))
        - Probability of Default = N(-Distance to Default)

        A larger distance to default means a safer company. As with the Iterative Distance to Default, the past
        year's return makes the probability rise after a year of losses and fall after a year of gains.

        The Black-Cox Model lets the company default when its assets first reach the default point at any time before
        the horizon, not only at the horizon, as bond covenants allow the debt holders to force a reorganisation once
        the assets fall that far (Black and Cox, 1976). It keeps the asset value, the asset volatility and the
        distance to default of the Merton solution and changes only the probability of default.

        The formula for the Black-Cox Model starts from the asset value V and the asset volatility $$sigma_V$$ of the
        Merton solution, with D the default point, r the risk free rate and T the horizon in years, and takes the
        log distance x of the assets from the default point and the drift $$nu$$ of the log asset value:

        - x = ln(V / D)
        - nu = r - sigma_V^2 / 2

        The probability of default is the chance that the log asset value reaches the default point at any time
        before T, with N the standard normal cumulative distribution function:

        - Probability of Default = N((-x - nu * T) / (sigma_V * sqrt(T))) + (D / V)^(2 * nu / sigma_V^2) *
          N((-x + nu * T) / (sigma_V * sqrt(T)))

        The distance to default is that of the Merton model:

        - Distance to Default = (x + nu * T) / (sigma_V * sqrt(T))

        The probability is never below that of the Merton Distance to Default, as a path that ends above the default
        point can touch it on the way; the gap is largest for volatile companies close to their default point.

        The CreditGrades Model of RiskMetrics (Finger et al., 2002) is a first passage model whose default barrier,
        the debt recovered in default, is uncertain. With a known barrier the assets need time to reach it, so a
        short horizon has almost no credit risk; an uncertain barrier may lie close to the assets already, so short
        horizons get a credit spread as well. It was built to give a credit default swap spread from the share
        price, its volatility and the debt per share, with all of the short- and long-term debt as the debt.

        The formula for the CreditGrades Model starts from the asset volatility $$sigma$$, derived from the share price
        S, its volatility $$sigma_S$$ and the debt per share D with an average recovery L of 0.5, and from d, the
        distance of the assets from the barrier, with $$lambda = 0.3$$ the uncertainty of the recovery:

        - sigma = sigma_S * S / (S + L * D)
        - d = (S + L * D) / (L * D) * exp(lambda^2)

        The survival probability to a horizon t follows from $$A(t)$$, the standard deviation of the log distance to
        the barrier at t, with N the standard normal cumulative distribution function:

        - A(t) = sqrt(sigma^2 * t + lambda^2)
        - Survival(t) = N(-A(t) / 2 + ln(d) / A(t)) - d * N(-A(t) / 2 - ln(d) / A(t))

        The credit spread is the premium of a credit default swap to the horizon t with a recovery R of 0.5 and r
        the risk free rate. $$H(t)$$ is the present value of the default payments, from G, the first-passage term of the
        CreditGrades technical document, and $$xi$$, the time shift with which the model spreads the uncertainty of the
        barrier over the horizon:

        - Credit Spread = r * (1 - R) * (1 - Survival(0) + H(t)) / (Survival(0) - Survival(t) * exp(-r * t) - H(t))
        - H(t) = exp(r * xi) * (G(t + xi) - G(xi))
        - G(u) = d^(z + 1 / 2) * N(-ln(d) / (sigma * sqrt(u)) - z * sigma * sqrt(u)) +
          d^(-z + 1 / 2) * N(-ln(d) / (sigma * sqrt(u)) + z * sigma * sqrt(u))
        - xi = lambda^2 / sigma^2
        - z = sqrt(1 / 4 + 2 * r / sigma^2)

        A lower survival probability and a wider spread mean more credit risk. The spread is in the units of the
        market's credit default swap spreads, which the model was built to track, so the two can be compared
        directly; a captive finance arm's debt raises the debt per share and with it the spread.

        For more information, see the following papers:

        - Merton Distance to Default: Merton, R.C. (1974). "On the Pricing of Corporate Debt: The Risk Structure of
          Interest Rates." The Journal of Finance, 29(2), 449-470.
        - Merton Distance to Default, Iterative Distance to Default: Crosbie, P. and Bohn, J. (2003). "Modeling
          Default Risk." Moody's KMV.
        - Iterative Distance to Default: Vassalou, M. and Xing, Y. (2004). "Default Risk in Equity Returns." The
          Journal of Finance, 59(2), 831-868.
        - Naive Distance to Default: Bharath, S.T. and Shumway, T. (2008). "Forecasting Default with the Merton
          Distance to Default Model." The Review of Financial Studies, 21(3), 1339-1369.
        - Black-Cox Model: Black, F. and Cox, J.C. (1976). "Valuing Corporate Securities: Some Effects of Bond
          Indenture Provisions." The Journal of Finance, 31(2), 351-367.
        - CreditGrades Model: Finger, C.C., Finkelstein, V., Lardy, J.-P., Pan, G., Ta, T. and Tierney, J. (2002).
          "CreditGrades Technical Document." RiskMetrics Group.

        Also known as:
        - Merton Distance to Default: Merton model, distance to default, DD, structural credit model, Merton credit
          spread, equity-implied credit spread
        - Iterative Distance to Default: KMV model, Moody's KMV, expected default frequency, EDF, default likelihood
          indicator
        - Naive Distance to Default: Bharath-Shumway distance to default, naive DD
        - Black-Cox Model: first passage model, Black-Cox default probability
        - CreditGrades Model: CreditGrades, CreditGrades credit default swap spread

        Referenced against:
        - FinancePy, MertonFirm.credit_spread (Merton Distance to Default): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/models/merton_firm.py#L124
        - FinancePy, MertonFirm.debt_value (Merton Distance to Default): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/models/merton_firm.py#L109

        Args:
            method (str, optional): The variant of the model. Options are: "merton" (Merton Distance to
                Default, Merton's two equations on the last day of the period, with the recovery rate and
                expected loss), "iterative" (Iterative Distance to Default, the KMV procedure on a year of daily
                market values), "naive" (Naive Distance to Default, Bharath and Shumway's closed form),
                "black_cox" (Black-Cox Model, default at the first passage of the default point) and
                "creditgrades" (CreditGrades Model, an uncertain default barrier, with a credit default swap
                spread). Defaults to "merton".
            time_horizon (float, optional): The horizon in years over which default is
                measured, and the maturity of the CreditGrades spread. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and period the Equity Value, Equity Volatility and Default
            Point, then per method: the Asset Value, Asset Volatility, Debt Value, Credit Spread
            (a decimal), Recovery Rate and Expected Loss ("merton"); the Asset Value, Asset
            Volatility and Asset Drift ("iterative"); the Past Return, Asset Value and Asset
            Volatility ("naive"); the Asset Value and Asset Volatility ("black_cox"); the Debt Per
            Share, Asset Volatility, Survival Probability and Credit Spread ("creditgrades"); and
            for every method but CreditGrades the Distance to Default, with the Probability of
            Default (a decimal) as the last row.

        Notes:
        - The probability is the model's risk-neutral probability.
        - Financial companies, whose debt is their raw material, are outside the model's
          intended use, and so is the debt of a captive finance arm (a carmaker's lending
          business), which raises the default point and the CreditGrades spread.
        - The iterative and naive methods use the past year's return of the assets or the
          shares as the expected return, so their probabilities rise after a year of losses
          and fall after a year of gains, as in the papers; the other methods are risk-neutral.
        - The credit spread of a one-year horizon is close to zero for all but the riskiest
          companies, well below the spreads their bonds trade at, a known shortfall of the
          model (Jones, Mason and Rosenfeld, 1984, The Journal of Finance, 39(3)).
        - The market capitalization, the equity volatility and the risk free rate are measured
          on the last trading day of each fiscal period (the filing day with `point_in_time`), the
          date of the balance sheet the default point comes from. The equity volatility is the
          annualized standard deviation of the daily returns over the 252 trading days (at least
          60) up to that day, and the default point the Short Term Debt plus half of the Long
          Term Debt.
        - The risk free rate is the Toolkit's (the 10-year Treasury yield unless set otherwise
          with `risk_free_rate`) on that day, converted from its semi-annual bond-equivalent
          quote to continuous compounding, where Vassalou and Xing (2004) and Bharath and
          Shumway (2008) use the one-year rate for a one-year horizon; the difference moves the
          distance to default only slightly.
        - The iterative method starts from an asset volatility of $$sigma_E * E / (E + D)$$ and
          solves every day's asset value with that day's risk free rate.
        - The CreditGrades debt per share is all of the Short Term Debt and Long Term Debt over
          the Weighted Average Shares Diluted.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["F", "AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_merton_distance_to_default().loc["F"]
        ```

        Which returns:

        |                        |        2021 |        2022 |        2023 |        2024 |        2025 |
        |:-----------------------|------------:|------------:|------------:|------------:|------------:|
        | Equity Value           | 8.37862e+10 | 4.66828e+10 | 4.92598e+10 | 3.98079e+10 | 5.22045e+10 |
        | Equity Volatility      | 0.4163      | 0.4912      | 0.3551      | 0.3601      | 0.3313      |
        | Default Point          | 9.3892e+10  | 9.45665e+10 | 9.945e+10   | 1.07294e+11 | 1.1133e+11  |
        | Asset Value            | 1.76273e+11 | 1.37643e+11 | 1.44969e+11 | 1.42359e+11 | 1.59043e+11 |
        | Asset Volatility       | 0.1979      | 0.1675      | 0.1207      | 0.1007      | 0.1088      |
        | Debt Value             | 9.24864e+10 | 9.09604e+10 | 9.57091e+10 | 1.02551e+11 | 1.06838e+11 |
        | Credit Spread          | 0           | 0.0005      | 0           | 0           | 0           |
        | Recovery Rate          | 0.9487      | 0.947       | 0.9697      | 0.9736      | 0.974       |
        | Expected Loss          | 0           | 0.0005      | 0           | 0           | 0           |
        | Distance to Default    | 3.1593      | 2.387       | 3.3801      | 3.2055      | 3.6038      |
        | Probability of Default | 0.0008      | 0.0085      | 0.0004      | 0.0007      | 0.0002      |
        """
        check_option(
            "method",
            method,
            ("merton", "iterative", "naive", "black_cox", "creditgrades"),
        )
        balance = self._balance_sheet_statement
        shares = self._rows(self._income_statement, "Weighted Average Shares Diluted")
        equity_value = (self._period_prices() * shares).reindex(
            index=self._tickers, columns=balance.columns
        )
        short_term_debt = self._rows(balance, "Short Term Debt").fillna(0)
        long_term_debt = self._rows(balance, "Long Term Debt").fillna(0)
        default_point = short_term_debt + 0.5 * long_term_debt

        # The volatility of the daily returns over the 252 trading days (at least 60) up to
        # the day the period's market value is taken on (the fiscal period end, or the filing
        # day with point_in_time), annualized, whether the statements are yearly or quarterly.
        daily_returns = self._historical_data["daily"]["Return"].reindex(
            columns=self._tickers
        )
        volatility = options_model.get_trailing_volatility(
            daily_returns,
            observations_per_year=pd.Series(
                credit_model.TRADING_DAYS, index=daily_returns.columns
            ),
            minimum_periods=60,
        )
        equity_volatility = self._values_at_market_dates(volatility)

        # The risk free rate on that same day, and the period's rate where the daily rates do
        # not reach it. The Treasury yield is quoted semi-annually (bond-equivalent) and the
        # model discounts with e^(-rT), so it is converted to its continuous equivalent.
        daily_risk_free = self._risk_free_rate_data["daily"]["Adj Close"]
        period_risk_free = self._period_risk_free_rate(balance.columns)
        risk_free = options_model.get_continuously_compounded_rate(
            self._values_at_market_dates(daily_risk_free).fillna(period_risk_free)
        )

        model_metrics = MERTON_METHOD_METRICS[method]
        results = {
            "Equity Value": equity_value,
            "Equity Volatility": equity_volatility,
            "Default Point": default_point,
            **{
                metric: pd.DataFrame(
                    index=self._tickers, columns=balance.columns, dtype=float
                )
                for metric in model_metrics
            },
        }
        inputs = {
            "past_return": (
                self._values_at_market_dates(
                    daily_returns.apply(
                        lambda returns: (1 + returns.dropna())
                        .rolling(credit_model.TRADING_DAYS, min_periods=200)
                        .apply(np.prod, raw=True)
                        - 1
                    )
                )
                if method == "naive"
                else None
            ),
            "debt_per_share": (short_term_debt + long_term_debt) / shares,
            "share_price": self._period_prices(),
            "market_dates": self._market_dates(),
        }

        for ticker in self._tickers:
            for period in balance.columns:
                model = self._merton_variant(
                    method,
                    ticker,
                    period,
                    equity_value,
                    equity_volatility,
                    default_point,
                    risk_free,
                    daily_risk_free,
                    shares,
                    inputs,
                    time_horizon,
                )
                for metric in model_metrics:
                    results[metric].loc[ticker, period] = model.get(metric, np.nan)

        return self._finish_score(results, rounding, first_columns=0)

    def _merton_variant(
        self,
        method: str,
        ticker: str,
        period: pd.Period,
        equity_value: pd.DataFrame,
        equity_volatility: pd.DataFrame,
        default_point: pd.DataFrame,
        risk_free: pd.DataFrame,
        daily_risk_free: pd.Series,
        shares: pd.DataFrame,
        inputs: dict,
        time_horizon: float,
    ) -> pd.Series:
        """
        One ticker and period of the Merton distance to default with the chosen method.

        Args:
            method (str): The method, see the Merton distance to default.
            ticker (str): The ticker.
            period (pd.Period): The statement period.
            equity_value (pd.DataFrame): The market capitalization per ticker and period.
            equity_volatility (pd.DataFrame): The annualized equity volatility.
            default_point (pd.DataFrame): The default point.
            risk_free (pd.DataFrame): The continuously compounded risk free rate on the
                market date of each period.
            daily_risk_free (pd.Series): The daily risk free rate as quoted.
            shares (pd.DataFrame): The diluted shares of every period.
            inputs (dict): The past return, debt per share, share price and market date per
                ticker and period.
            time_horizon (float): The horizon in years.

        Returns:
            pd.Series: The model's values.
        """
        equity = float(equity_value.loc[ticker, period])
        sigma_e = float(equity_volatility.loc[ticker, period])
        point = float(default_point.loc[ticker, period])
        rate = float(risk_free.loc[ticker, period])

        if method == "naive":
            model = credit_model.get_naive_distance_to_default(
                equity,
                sigma_e,
                point,
                float(inputs["past_return"].loc[ticker, period]),
                time_horizon,
            )
            model["Past Return"] = float(inputs["past_return"].loc[ticker, period])
            return model

        if method == "creditgrades":
            model = credit_model.get_creditgrades_model(
                float(inputs["share_price"].loc[ticker, period]),
                sigma_e,
                float(inputs["debt_per_share"].loc[ticker, period]),
                rate,
                time_horizon,
            )
            model["Debt Per Share"] = float(
                inputs["debt_per_share"].loc[ticker, period]
            )
            return model

        if method == "iterative":
            market_date = inputs["market_dates"].loc[ticker, period]
            close = mask_non_trading_days(self._historical_data["daily"], "Close")[
                ticker
            ]
            rates = daily_risk_free.copy()
            for daily in (close, rates):
                if isinstance(daily.index, pd.PeriodIndex):
                    daily.index = daily.index.to_timestamp()
            year = close.loc[:market_date].dropna().iloc[-credit_model.TRADING_DAYS :]
            # As for the other methods, a period whose market date the prices do not reach
            # (within 10 days) has no market value rather than an older one.
            if year.empty or (market_date - year.index[-1]).days > 10:  # noqa: PLR2004
                return pd.Series(dtype=float)
            rates = options_model.get_continuously_compounded_rate(
                rates.reindex(year.index).ffill().fillna(rate)
            )
            return credit_model.get_iterative_merton_model(
                year * float(shares.loc[ticker, period]), point, rates, time_horizon
            )

        model = credit_model.get_merton_model(
            equity_value=equity,
            equity_volatility=sigma_e,
            default_point=point,
            risk_free_rate=rate,
            time_horizon=time_horizon,
        )
        if method == "black_cox":
            model["Probability of Default"] = (
                credit_model.get_black_cox_default_probability(
                    model["Asset Value"],
                    model["Asset Volatility"],
                    point,
                    rate,
                    time_horizon,
                )
                if point > 0
                else 0.0
            )
            return model

        recovery = credit_model.get_merton_recovery_rate(
            model["Asset Value"], model["Asset Volatility"], point, rate, time_horizon
        )
        model["Recovery Rate"] = recovery
        model["Expected Loss"] = model["Probability of Default"] * (1 - recovery)
        return model

    def _sp500_market_data(
        self, close: pd.DataFrame, consequence: str
    ) -> tuple[pd.Series, pd.Series]:
        """
        The S&P 500 total return index and the total market value of its companies on every
        day from the first date of the prices up to today (its total market value is known
        for the latest date only and scaled back with the price index), the market of the
        Campbell-Hilscher-Szilagyi and Shumway models.

        Args:
            close (pd.DataFrame): The daily prices with a DatetimeIndex, whose first date the
                index data starts at.
            consequence (str): What a missing total market value leaves NaN, for the warning.

        Returns:
            tuple[pd.Series, pd.Series]: The daily total return index and total market value,
            empty or NaN where not available.
        """
        index_data, latest_market_value = (
            self._sp500_function(
                close.index.min().strftime("%Y-%m-%d"),
                pd.Timestamp.today().strftime("%Y-%m-%d"),
            )
            if self._sp500_function is not None and not close.empty
            else (pd.DataFrame(), pd.Series(dtype=float))
        )
        price_index = index_data.get("Price Index", pd.Series(dtype=float))
        total_return_index = index_data.get(
            "Total Return Index", pd.Series(dtype=float)
        )
        index_market_value = chs_model.get_index_market_value(
            price_index, latest_market_value
        )
        if index_market_value.dropna().empty:
            logger.warning(
                "The total market value of the S&P 500 (its constituents and their market "
                "capitalizations from FinancialModelingPrep) is not available, so %s.",
                consequence,
            )
        return total_return_index, index_market_value

    @handle_errors
    @transform_result
    def get_campbell_hilscher_szilagyi_score(
        self,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the probability of failure of Campbell, Hilscher and Szilagyi (2008), a logit
        model that combines accounting figures with market data to predict failure.

        The failure model of Campbell, Hilscher and Szilagyi (2008) predicts whether a company will fail, which
        means a bankruptcy filing, a delisting or a D (default) rating. It measures profitability and leverage
        against the market value of the assets rather than the book value, and adds the excess return of the
        shares, their volatility, the company's size, its cash, its market-to-book ratio and its share price. In
        the paper it predicts failure better than Shumway's (2001) model and than the Merton distance to default.

        The model is the 12-month-ahead logit of Table IV, column (3), of the paper.

        The formula for the Campbell-Hilscher-Szilagyi model is as follows:

            - LPFD = -9.164 - 20.264 * NIMTAAVG + 1.416 * TLMTA - 7.129 * EXRETAVG + 1.411 * SIGMA -
              0.045 * RSIZE - 2.132 * CASHMTA + 0.075 * MB - 0.058 * PRICE
            - Failure Probability = 1 / (1 + exp(-LPFD))
            - MTA = Market Value of Equity + Total Liabilities
            - NIMTA = Quarterly Net Income / MTA
            - NIMTAAVG = (1 - phi^3) / (1 - phi^12) * (NIMTA + phi^3 * NIMTA(t-1) + phi^6 * NIMTA(t-2) +
              phi^9 * NIMTA(t-3))
            - EXRET = ln(1 + Return) - ln(1 + Index Return)
            - EXRETAVG = (1 - phi) / (1 - phi^12) * sum(k=0..11, phi^k * EXRET(t-k))
            - phi = 2^(-1 / 3)
            - TLMTA = Total Liabilities / MTA
            - CASHMTA = Cash and Short Term Investments / MTA
            - Adjusted Book Equity = Book Equity + 0.1 * (Market Value of Equity - Book Equity)
            - MB = Market Value of Equity / Adjusted Book Equity
            - SIGMA = sqrt(252 / (N - 1) * sum(i=1..N, r_i^2))
            - RSIZE = ln(Market Value of Equity / Index Market Value)
            - PRICE = ln(min(Share Price, 15))

        Where MTA is the market value of total assets. NIMTAAVG is the average of NIMTA over four quarters
        (NIMTA(t-k) is that of k quarters before) and EXRETAVG the average of the monthly EXRET over twelve
        months (EXRET(t-k) is that of k months before), with weights that halve every quarter. Index Return is
        the return of the S&P 500 and Index Market Value the total market value of the S&P 500. SIGMA is the
        annualized volatility around zero of the N daily returns $$r_i$$ of the three months before, NaN with fewer
        than five non-zero returns.

        The Adjusted Book Equity follows Cohen, Polk and Vuolteenaho (2003), and a value that is still not
        positive becomes 1. Book Equity is Total Shareholder Equity plus Deferred Tax Liabilities minus
        Preferred Stock (Davis, Fama and French, 2000), the latter two counted as zero when not reported.

        The probability is that of failing in the month 12 months ahead, given that the
        company survives until then. It is a monthly probability, not the probability of
        failing within a year. For comparison, between 0.4% and 3.7% of the companies in the
        paper's sample failed per year from 1983 to 2003 (Table I).

        Also known as: CHS model, failure probability, distress risk, default probability, LPFD.

        Args:
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and period the eight variables as they enter the model,
            the CHS Score (LPFD) and the Failure Probability (a decimal).

        Notes:
            - The market value of equity is the closing price times the diluted weighted average
              shares, the returns are total returns (Adj Close) against the S&P 500 total return
              index (^SP500TR), and every market variable is measured on the day each period's
              figures apply from (the fiscal period end, or the filing day with `point_in_time`): no
              market data after that day is used.
            - Winsorization: the paper winsorizes every variable at the 5th and 95th
              percentiles of the monthly cross-section of all US companies, which a
              calculation per company cannot repeat. Each variable (NIMTA per quarter, EXRET
              per month) is clipped instead to the range the winsorized variables span in
              the paper's full sample (Table II, minimum and maximum): NIMTA -0.069 to 0.028,
              TLMTA 0.036 to 0.923, EXRET -0.243 to 0.218, RSIZE -13.568 to -6.773, SIGMA
              0.153 to 1.353, CASHMTA 0.002 to 0.358, MB 0.358 to 6.471 and PRICE -0.065 to
              2.708. The variables are shown clipped, as they enter the score; a company
              larger than about 0.1% of the S&P 500 has the largest RSIZE the paper used.
            - RSIZE: the total market value of the S&P 500 is the sum of the latest market
              capitalizations of its current companies (FinancialModelingPrep, each company
              once), scaled back to each date with the S&P 500 price index (^GSPC). This
              holds the companies and share counts of the latest date: changes in the index
              membership and share counts that S&P offsets with its divisor are not
              followed, and the index weighs float-adjusted shares while the total counts all
              shares. As RSIZE enters with a coefficient of -0.045, an error of 5% in the
              total moves the score by about 0.002. Without an API key that has access to
              the constituents, RSIZE and the probability are NaN.
            - On yearly statements NIMTAAVG is a quarter of the yearly net income over the
              market value of total assets at the year end, equal weights for the four
              quarters instead of weights that halve every quarter; on quarterly statements
              it is calculated as in the paper. A missing quarter or month leaves the average
              NaN where the paper fills it with the cross-sectional mean.
            - PRICE uses the split-adjusted closing price, so for a company that split its
              shares (or reverse-split them) after the period, the price differs from the
              price traded then by the split ratio, which matters only below $15.
            - The paper lags the accounting figures by two months so they are known; set
              `point_in_time` on the Toolkit to measure on the filing day instead of the
              fiscal period end.
            - The coefficients were estimated on US companies from 1963 to 2003 with the S&P
              500 as the market. For a company listed in another currency, its market value
              is compared with the dollar total of the S&P 500, which moves RSIZE by the log
              of the exchange rate (about 0.004 on the score for the euro).

        References:
        - Campbell, J.Y., Hilscher, J. and Szilagyi, J. (2008). "In Search of Distress Risk."
          The Journal of Finance, 63(6), 2899-2939.
        - Cohen, R.B., Polk, C. and Vuolteenaho, T. (2003). "The Value Spread." The Journal
          of Finance, 58(2), 609-641.
        - Davis, J.L., Fama, E.F. and French, K.R. (2000). "Characteristics, Covariances, and
          Average Returns: 1929 to 1997." The Journal of Finance, 55(1), 389-406.
        - Shumway, T. (2001). "Forecasting Bankruptcy More Accurately: A Simple Hazard
          Model." The Journal of Business, 74(1), 101-124.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["F", "AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_campbell_hilscher_szilagyi_score().loc["F"]
        ```

        Which returns:

        |                                        |    2021 |    2022 |    2023 |    2024 |    2025 |
        |:---------------------------------------|--------:|--------:|--------:|--------:|--------:|
        | Net Income to Market Assets (NIMTAAVG) |  0.0153 | -0.0019 |  0.0039 |  0.0052 | -0.0067 |
        | Liabilities to Market Assets (TLMTA)   |  0.7133 |  0.82   |  0.8239 |  0.8579 |  0.8291 |
        | Excess Return (EXRETAVG)               |  0.0573 | -0.0308 | -0.007  | -0.037  |  0.015  |
        | Volatility (SIGMA)                     |  0.4477 |  0.4187 |  0.4069 |  0.3133 |  0.3746 |
        | Relative Size (RSIZE)                  | -6.773  | -6.773  | -6.7827 | -7.2053 | -7.0859 |
        | Cash to Market Assets (CASHMTA)        |  0.1697 |  0.1699 |  0.1436 |  0.1369 |  0.126  |
        | Market to Book (MB)                    |  1.567  |  1.0379 |  1.1113 |  0.8788 |  1.3456 |
        | Log Price (PRICE)                      |  2.708  |  2.4536 |  2.5006 |  2.2925 |  2.5741 |
        | CHS Score                              | -8.3383 | -7.2758 | -7.5146 | -7.3842 | -7.4308 |
        | Failure Probability                    |  0.0002 |  0.0007 |  0.0005 |  0.0006 |  0.0006 |
        """
        balance = self._balance_sheet_statement
        periods = balance.columns
        tickers = self._tickers

        dates = self._market_dates()

        # The daily data from a year before the start date, so that the excess returns of
        # the first periods have their twelve months.
        daily = self._historical_data.get("lookback")
        if daily is None or daily.empty:
            daily = self._historical_data["daily"]
        close = daily["Close"].reindex(columns=tickers)
        close.index = close.index.to_timestamp()
        adjusted_close = daily["Adj Close"].reindex(columns=tickers)
        adjusted_close.index = adjusted_close.index.to_timestamp()
        daily_returns = daily["Return"].reindex(columns=tickers)
        daily_returns.index = daily_returns.index.to_timestamp()

        total_return_index, index_market_value = self._sp500_market_data(
            close, "the relative size (RSIZE) and the failure probability are NaN"
        )

        price = helpers.values_on_or_before(close, dates)
        shares = self._rows(self._income_statement, "Weighted Average Shares Diluted")
        market_equity = price * shares.reindex(index=tickers, columns=periods)
        total_liabilities = self._rows(balance, "Total Liabilities")
        market_total_assets = chs_model.get_market_total_assets(
            market_equity, total_liabilities
        )
        book_equity = (
            self._rows(balance, "Total Shareholder Equity")
            + self._rows(balance, "Deferred Tax Liabilities").fillna(0)
            - self._rows(balance, "Preferred Stock").fillna(0)
        )

        # NIMTA is a quarterly figure: a yearly net income counts as four equal quarters.
        net_income = self._rows(self._income_statement, "Net Income")
        quarterly_net_income = net_income if self._quarterly else net_income / 4
        net_income_to_market_total_assets = chs_model.get_winsorized_variable(
            calendar_periods(quarterly_net_income / market_total_assets),
            "NIMTA",
        )
        net_income_average = (
            chs_model.get_geometric_average(
                [net_income_to_market_total_assets.T.shift(lag).T for lag in range(4)],
                chs_model.MONTHLY_DECAY**3,
            ).reindex(columns=periods)
            if self._quarterly
            else net_income_to_market_total_assets.reindex(columns=periods)
        )

        monthly_excess_returns = chs_model.get_monthly_log_excess_returns(
            adjusted_close,
            total_return_index.dropna(),
            dates,
        )
        excess_return_average = chs_model.get_geometric_average(
            [
                chs_model.get_winsorized_variable(excess_return, "EXRET")
                for excess_return in monthly_excess_returns
            ],
            chs_model.MONTHLY_DECAY,
        )

        index_value = helpers.values_on_or_before(
            pd.DataFrame(
                {ticker: index_market_value for ticker in tickers},
                index=index_market_value.index,
            ),
            dates,
        )

        variables = {
            "NIMTAAVG": net_income_average,
            "TLMTA": chs_model.get_winsorized_variable(
                total_liabilities / market_total_assets, "TLMTA"
            ),
            "EXRETAVG": excess_return_average,
            "SIGMA": chs_model.get_winsorized_variable(
                chs_model.get_sigma(daily_returns, dates), "SIGMA"
            ),
            "RSIZE": chs_model.get_winsorized_variable(
                chs_model.get_relative_size(market_equity, index_value), "RSIZE"
            ),
            "CASHMTA": chs_model.get_winsorized_variable(
                self._rows(balance, "Cash and Short Term Investments")
                / market_total_assets,
                "CASHMTA",
            ),
            "MB": chs_model.get_winsorized_variable(
                market_equity
                / chs_model.get_adjusted_book_equity(book_equity, market_equity),
                "MB",
            ),
            "PRICE": chs_model.get_winsorized_variable(
                chs_model.get_log_price(price), "PRICE"
            ),
        }

        chs_score = chs_model.get_chs_score(
            net_income_to_market_total_assets_average=variables["NIMTAAVG"],
            total_liabilities_to_market_total_assets=variables["TLMTA"],
            excess_return_average=variables["EXRETAVG"],
            sigma=variables["SIGMA"],
            relative_size=variables["RSIZE"],
            cash_to_market_total_assets=variables["CASHMTA"],
            market_to_book=variables["MB"],
            log_price=variables["PRICE"],
        )

        results = {
            "Net Income to Market Assets (NIMTAAVG)": variables["NIMTAAVG"],
            "Liabilities to Market Assets (TLMTA)": variables["TLMTA"],
            "Excess Return (EXRETAVG)": variables["EXRETAVG"],
            "Volatility (SIGMA)": variables["SIGMA"],
            "Relative Size (RSIZE)": variables["RSIZE"],
            "Cash to Market Assets (CASHMTA)": variables["CASHMTA"],
            "Market to Book (MB)": variables["MB"],
            "Log Price (PRICE)": variables["PRICE"],
            "CHS Score": chs_score,
            "Failure Probability": chs_model.get_chs_failure_probability(chs_score),
        }

        return self._finish_score(
            {name: frame.astype(float) for name, frame in results.items()},
            rounding,
            first_columns=0,
        )

    @handle_errors
    @transform_result
    def get_shumway_score(
        self,
        method: str = "combined",
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the bankruptcy probability of Shumway's (2001) hazard model, which combines
        two accounting ratios of Zmijewski's model with three market variables.

        Shumway's (2001) hazard model predicts how likely a company is to file for bankruptcy from two
        accounting ratios of Zmijewski's model and three market variables: the company's size relative to the
        market, its excess return over the past year and the volatility of its returns that the market does not
        explain. Shumway estimated it as a discrete-time hazard model (a logit on every firm year), which uses
        every year a company is observed rather than one per company, and found that the market variables
        predict bankruptcy better than most accounting ratios.

        The model is Table 6 of the paper: Combined H is panel B (the combined model) and Market H panel A (the
        market model), and H in the probability is the score of the chosen model.

        The formula for the Shumway hazard model is as follows:

            - Combined H = -13.303 - 1.982 * NITA + 3.593 * TLTA - 0.467 * RELSIZE - 1.809 * EXRET +
              5.791 * SIGMA
            - Market H = -12.027 - 0.503 * RELSIZE - 2.072 * EXRET + 9.834 * SIGMA
            - Bankruptcy Probability = exp(H) / (1 + exp(H))
            - NITA = Net Income / Total Assets
            - TLTA = Total Liabilities / Total Assets
            - RELSIZE = ln(Market Value of Equity / Index Market Value)
            - EXRET = prod(m=1..12, 1 + Return_m) - prod(m=1..12, 1 + Index Return_m)
            - Return_m = a + b * Index Return_m + e_m
            - SIGMA = sqrt(sum(m=1..12, e_m^2) / (12 - 2))

        Where NITA is the NI/TA and TLTA the TL/TA. EXRET is the return of the shares over the past twelve
        months, cumulated from the monthly returns $$Return_m$$, minus that of the S&P 500 total return index (Index
        $$Return_m$$), and Index Market Value is the total market value of the S&P 500. SIGMA is the standard
        deviation of the residuals $$e_m$$ of a regression of the twelve monthly returns of the shares on those of
        the S&P 500 (the standard error of the regression), a monthly figure.

        The probability is that of a bankruptcy filing in the year after the period, the
        statements and market data being known at its end. For comparison, 300 of the 39,745 firm
        years in Shumway's sample ended in bankruptcy (0.75%).

        For more information, see the following sources:

        - Shumway, T. (2001). "Forecasting Bankruptcy More Accurately: A Simple Hazard Model."
          The Journal of Business, 74(1), 101-124.
        - Zmijewski, M. E. (1984). "Methodological Issues Related to the Estimation of Financial
          Distress Prediction Models." Journal of Accounting Research, 22, 59-82.

        Also known as: Shumway hazard model, hazard model bankruptcy probability, Shumway score.

        Args:
            method (str, optional): The variant of the hazard model. Options are: "combined" (the
                market and accounting variables, Table 6, panel B) or "market" (the market variables only,
                panel A, which also works for companies without statements). Defaults to "combined".
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and period the variables as they enter the model (NI/TA and
            TL/TA only for the combined model), the Shumway Score (H) and the Bankruptcy
            Probability (a decimal).

        Notes:
        - Truncation: Shumway truncates every variable at the 1st and 99th percentiles of his
          sample, which a calculation per company cannot repeat. Each variable is clipped instead
          to the range it spans in the paper's sample after truncation (Table 1, minimum and
          maximum): NI/TA -0.329 to 0.231, TL/TA 0.090 to 1.028, RELSIZE -13.616 to -6.115,
          EXRET -0.817 to 2.181 and SIGMA 0.030 to 0.325. A company larger than about 0.2% of the
          S&P 500 has the largest RELSIZE the paper used.
        - The market: Shumway compares with all NYSE and AMEX companies (the value-weighted CRSP
          index and their total market value); this uses the S&P 500, its total return index
          (^SP500TR) and the total market value of its companies (see
          the Campbell-Hilscher-Szilagyi score), which holds most of the US market value. As
          RELSIZE enters with -0.467, a total market value 25% too low moves the score by about
          -0.1. Without an API key that has access to the constituents, RELSIZE and the
          probability are NaN.
        - The market value of equity is the closing price times the diluted weighted average
          shares, the returns are total returns (Adj Close), and every market variable is
          measured up to the day each period's figures apply from (the fiscal period end, or the
          filing day with `point_in_time`): no later data is used. Shumway lags the statements by
          at least six months so they are known; set `point_in_time` on the Toolkit to measure on
          the filing day instead.
        - On quarterly statements the net income is that of the trailing twelve months, as the
          model was estimated on yearly figures.
        - A month without a price leaves EXRET and SIGMA NaN, where Shumway substitutes the
          market return for a missing month.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["F", "AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_shumway_score().loc["F"]
        ```

        Which returns:

        |                                     |    2021 |    2022 |    2023 |    2024 |    2025 |
        |:------------------------------------|--------:|--------:|--------:|--------:|--------:|
        | Net Income to Total Assets (NI/TA)  |  0.0698 | -0.0077 |  0.0159 |  0.0206 | -0.0283 |
        | Liabilities to Total Assets (TL/TA) |  0.8108 |  0.8313 |  0.8434 |  0.8427 |  0.8756 |
        | Relative Size (RELSIZE)             | -6.2444 | -6.6131 | -6.7763 | -7.1989 | -7.0795 |
        | Excess Return (EXRET)               |  1.0878 | -0.2407 | -0.1047 | -0.3812 |  0.2447 |
        | Idiosyncratic Volatility (SIGMA)    |  0.111  |  0.0861 |  0.1102 |  0.0533 |  0.036  |
        | Shumway Score                       | -8.9366 | -6.2785 | -6.3123 | -5.9556 | -7.0292 |
        | Bankruptcy Probability              |  0.0001 |  0.0019 |  0.0018 |  0.0026 |  0.0009 |
        """
        method = method.lower()
        check_option("method", method, ("combined", "market"))

        balance = self._balance_sheet_statement
        periods = balance.columns
        tickers = self._tickers
        dates = self._market_dates()

        # The daily data from a year before the start date, so that the first periods have their twelve months of returns.  # noqa: E501
        daily = self._historical_data.get("lookback")
        if daily is None or daily.empty:
            daily = self._historical_data["daily"]
        close = daily["Close"].reindex(columns=tickers)
        close.index = close.index.to_timestamp()
        adjusted_close = daily["Adj Close"].reindex(columns=tickers)
        adjusted_close.index = adjusted_close.index.to_timestamp()

        total_return_index, index_market_value = self._sp500_market_data(
            close, "the relative size (RELSIZE) and the bankruptcy probability are NaN"
        )

        price = helpers.values_on_or_before(close, dates)
        shares = self._rows(self._income_statement, "Weighted Average Shares Diluted")
        market_equity = price * shares.reindex(index=tickers, columns=periods)
        index_value = helpers.values_on_or_before(
            pd.DataFrame(
                {ticker: index_market_value for ticker in tickers},
                index=index_market_value.index,
            ),
            dates,
        )

        company_returns = shumway_model.get_monthly_returns(adjusted_close, dates)
        market_returns = shumway_model.get_monthly_returns(
            pd.DataFrame(
                {ticker: total_return_index.dropna() for ticker in tickers},
                index=total_return_index.dropna().index,
            ),
            dates,
        )

        variables = {
            "RELSIZE": shumway_model.get_truncated_variable(
                chs_model.get_relative_size(market_equity, index_value), "RELSIZE"
            ),
            "EXRET": shumway_model.get_truncated_variable(
                shumway_model.get_excess_return(company_returns, market_returns),
                "EXRET",
            ),
            "SIGMA": shumway_model.get_truncated_variable(
                shumway_model.get_residual_sigma(company_returns, market_returns),
                "SIGMA",
            ),
        }
        if method == "combined":
            total_assets = self._rows(balance, "Total Assets")
            total_assets = total_assets.where(total_assets > 0)
            net_income = trailing_sum(
                self._rows(self._income_statement, "Net Income"),
                4 if self._quarterly else None,
            )
            variables["NI/TA"] = shumway_model.get_truncated_variable(
                net_income / total_assets, "NI/TA"
            )
            variables["TL/TA"] = shumway_model.get_truncated_variable(
                self._rows(balance, "Total Liabilities") / total_assets, "TL/TA"
            )

        score = shumway_model.get_shumway_score(
            net_income_to_total_assets=variables.get("NI/TA", 0.0),
            total_liabilities_to_total_assets=variables.get("TL/TA", 0.0),
            relative_size=variables["RELSIZE"],
            excess_return=variables["EXRET"],
            sigma=variables["SIGMA"],
            method=method,
        )

        results = {}
        if method == "combined":
            results["Net Income to Total Assets (NI/TA)"] = variables["NI/TA"]
            results["Liabilities to Total Assets (TL/TA)"] = variables["TL/TA"]
        results["Relative Size (RELSIZE)"] = variables["RELSIZE"]
        results["Excess Return (EXRET)"] = variables["EXRET"]
        results["Idiosyncratic Volatility (SIGMA)"] = variables["SIGMA"]
        results["Shumway Score"] = score
        results["Bankruptcy Probability"] = (
            shumway_model.get_shumway_bankruptcy_probability(score)
        )

        return self._finish_score(
            {name: frame.astype(float) for name, frame in results.items()},
            rounding,
            first_columns=0,
        )

    @handle_errors
    @transform_result
    def get_synthetic_credit_rating(
        self,
        firm_type: str = "auto",
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate a synthetic credit rating and the cost of debt that comes with it, from the
        interest coverage ratio (EBIT divided by interest expense), following Aswath Damodaran.

        A synthetic credit rating is the rating a company would get on the strength of its interest coverage
        ratio, and the cost of debt that goes with it. It answers the question a valuation needs answered for
        the discount rate: at what rate could this company borrow today? Most companies have no traded bonds and
        no rating of their own, so Damodaran (2012) maps the coverage ratio to the rating that rated companies
        with a similar ratio have, and that rating to the default spread its bonds trade at over the risk free
        rate. His table links the two from all rated companies in the United States, and takes the spreads from
        traded bonds.

        The formula for the synthetic credit rating is as follows:

        - Interest Coverage Ratio = EBIT / Interest Expense
        - Pre Tax Cost of Debt = Risk Free Rate + Default Spread

        Where EBIT is the reported Operating Income and Interest Expense the interest expense of the income
        statement of the same period, Rating and Default Spread the row of Damodaran's table whose coverage range
        holds the ratio and Risk Free Rate the Toolkit's risk free rate of that period; the Pre Tax Cost of Debt is a
        yearly rate as a decimal. The table has separate ranges for large companies,
        smaller and riskier companies, which need a higher coverage for the same rating, and financial companies.
        By default a company counts as large when its market capitalization at the end of the period is above
        five billion.

        The higher the coverage, the better the rating and the lower the spread: a company whose operating income
        covers its interest many times over gets the top rating, one whose operating income does not cover its
        interest falls to the bottom of the scale. The pre-tax cost of debt is the cost of debt to use in the
        weighted average cost of capital, after tax, and a synthetic rating that differs much from an actual
        rating is worth a look at what the agencies see that the coverage ratio does not.

        One ratio is a narrow basis for a rating: an actual rating also reflects the leverage, the size, the
        business and the terms of the debt, so the synthetic rating is a starting point rather than a substitute. The
        coverage ratio of a single year swings with the business cycle and with one-off items in the operating
        income, so a company can jump several notches from one year to the next, as in a year with an operating
        loss. Operating leases capitalized under IFRS 16 move part of the
        rent below the operating line into interest, which changes the ratio without any change in the business.
        The spreads are those of Damodaran's latest table, applied to every period with that period's risk free
        rate, so the history shows today's spreads rather than the spreads of the time. A company without
        reported interest gets the top rating even when it has debt whose interest is not shown separately.

        For more information, see the following book and data:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 8.
        - Damodaran, A. "Ratings, Interest Coverage Ratios and Default Spread."
          https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/ratings.html
        - IFRS Foundation, IFRS 16 Leases: https://www.ifrs.org/issued-standards/list-of-standards/ifrs-16-leases/

        Also known as: implied credit rating, interest coverage rating, cost of debt.

        Args:
            firm_type (str, optional): The table to use. Options are: "large" (market capitalization above five
                billion), "small" (smaller and riskier firms), "financial" (banks and other financial firms), "auto"
                (large or small from the market capitalization of every period). Defaults to "auto".
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and period the Interest Coverage Ratio, Rating, Default
            Spread, Risk Free Rate and Pre-tax Cost of Debt.

        Notes:
        - The table, with this year's default spreads, is read from Damodaran's website.
        - A period without interest expense (reported as zero or not reported) and with a
          positive EBIT has an infinite coverage ratio, which Damodaran's tables map to the
          highest rating (Aaa/AAA): there is no interest the operating income has to cover.
          Its coverage ratio shows as NaN. This also holds for a company with debt whose
          statements do not report its interest separately, such as Apple from its fiscal
          year 2024. The rating is NaN where the EBIT (Operating Income) is missing, and for
          an operating loss without interest expense, as the coverage ratio then says
          nothing about the rating the company would get if it borrowed.
        - A coverage ratio below the lowest bound of the table gets the worst rating.
        - The market capitalization is compared with five billion in the reporting
          currency; for companies that do not report in US dollars, pass the firm type.
        - The Pre-tax Cost of Debt is in the currency of the risk free rate, the Toolkit's
          one rate for every ticker: a company that reports in another currency is said in
          a warning, and gets the cost of debt in its own currency from a Toolkit with the
          risk free rate of that currency, such as the euro area spot rates of the ECB.
        - The Total of a basket has no share price; its market capitalization is the sum
          of those of its companies, and is missing when one of them has none.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["F", "AAPL", "T"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_synthetic_credit_rating()
        ```

        Which returns:

        |      |                         | 2021     | 2022    | 2023    | 2024     | 2025    |
        |:-----|:------------------------|:---------|:--------|:--------|:---------|:--------|
        | AAPL | Interest Coverage Ratio | 41.1905  | 40.7496 | 29.062  |          |         |
        | AAPL | Rating                  | Aaa/AAA  | Aaa/AAA | Aaa/AAA | Aaa/AAA  | Aaa/AAA |
        | AAPL | Default Spread          | 0.004    | 0.004   | 0.004   | 0.004    | 0.004   |
        | AAPL | Risk Free Rate          | 0.0144   | 0.0296  | 0.0397  | 0.0421   | 0.0429  |
        | AAPL | Pre-tax Cost of Debt    | 0.0184   | 0.0336  | 0.0437  | 0.0461   | 0.0469  |
        | F    | Interest Coverage Ratio | 2.7915   | 5.0905  | 4.1306  | 4.5695   | 2.0191  |
        | F    | Rating                  | Baa2/BBB | A2/A    | A3/A-   | A2/A     | Ba2/BB  |
        | F    | Default Spread          | 0.0111   | 0.0078  | 0.0089  | 0.0078   | 0.0184  |
        | F    | Risk Free Rate          | 0.0144   | 0.0296  | 0.0397  | 0.0421   | 0.0429  |
        | F    | Pre-tax Cost of Debt    | 0.0255   | 0.0374  | 0.0486  | 0.0499   | 0.0613  |
        | T    | Interest Coverage Ratio | 3.856    | -0.7472 | 3.7011  | 2.8183   | 3.5511  |
        | T    | Rating                  | A3/A-    | D2/D    | A3/A-   | Baa2/BBB | A3/A-   |
        | T    | Default Spread          | 0.0089   | 0.19    | 0.0089  | 0.0111   | 0.0089  |
        | T    | Risk Free Rate          | 0.0144   | 0.0296  | 0.0397  | 0.0421   | 0.0429  |
        | T    | Pre-tax Cost of Debt    | 0.0233   | 0.2196  | 0.0486  | 0.0532   | 0.0518  |
        """
        firm_type = firm_type.lower()
        check_option("firm_type", firm_type, ("auto", "large", "small", "financial"))

        table = damodaran_model.get_synthetic_rating_table()
        if table.empty:
            raise ValueError(
                "Damodaran's synthetic rating table could not be retrieved."
            )

        ebit = self._rows(self._income_statement, "Operating Income")
        interest = self._rows(self._income_statement, "Interest Expense").abs()
        # Damodaran treats a company without interest expense as having an infinite coverage
        # ratio, the highest rating: a positive EBIT with an interest expense of zero or none
        # reported. An operating loss without interest says nothing about the rating the
        # company would get if it borrowed, and without an EBIT there is no ratio: both NaN.
        coverage = (
            (ebit / interest.where(interest > 0))
            .mask(~(interest > 0) & (ebit > 0), float("inf"))
            .where(ebit.notna())
        )

        market_cap = self._period_prices() * self._rows(
            self._income_statement, "Weighted Average Shares Diluted"
        )
        if "Total" in self._tickers:
            # The Total of a basket has no share price, so its size is the summed market cap of
            # its companies, as in the ratios; without that it would always read the small table.
            market_cap = valuation_model.get_basket_market_cap(
                market_cap.drop(index="Total").T
            ).T

        risk_free = self._period_risk_free_rate(coverage.columns)

        # The default spread is added to the risk free rate of the currency the company borrows
        # in (Damodaran), while the Toolkit has one risk free rate for every ticker.
        currencies = self._statement_currencies.reindex(self._tickers).dropna()
        other_currency = currencies[currencies != self._risk_free_rate_currency]
        if self._risk_free_rate_currency and len(other_currency):
            logger.warning(
                "The pre-tax cost of debt adds the default spread to the risk free rate of the "
                "Toolkit, which is in %s, while %s report in another currency, so their cost of "
                "debt mixes the two: analyze them in a Toolkit with the risk free rate of their "
                'currency (risk_free_rate="eur_10y" for the euro).',
                self._risk_free_rate_currency,
                ", ".join(
                    f"{ticker} ({currency})"
                    for ticker, currency in other_currency.items()
                ),
            )

        rows = {}
        for ticker in self._tickers:
            for period in coverage.columns:
                ratio = coverage.loc[ticker, period]
                if pd.isna(ratio):
                    continue
                kind = firm_type
                if kind == "auto":
                    cap = market_cap.loc[ticker, period]
                    kind = (
                        "large"
                        if pd.notna(cap) and cap > credit_model.LARGE_FIRM_MARKET_CAP
                        else "small"
                    )
                rating, spread = credit_model.get_synthetic_rating(
                    float(ratio), table[table["Firm Type"] == kind.capitalize()]
                )
                rate = float(risk_free.get(period, float("nan")))
                rows[(ticker, period)] = {
                    "Interest Coverage Ratio": (
                        float(ratio) if ratio != float("inf") else float("nan")
                    ),
                    "Rating": rating,
                    "Default Spread": spread,
                    "Risk Free Rate": rate,
                    "Pre-tax Cost of Debt": rate + spread,
                }

        if not rows:
            raise ValueError("No interest coverage ratio could be calculated.")

        long = pd.DataFrame(rows).T
        numeric = [
            "Interest Coverage Ratio",
            "Default Spread",
            "Risk Free Rate",
            "Pre-tax Cost of Debt",
        ]
        long[numeric] = apply_rounding(
            long[numeric].astype(float),
            rounding if rounding is not None else self._rounding,
        )
        result = long.stack().unstack(level=1)
        result.index.names = [None, None]
        order = {name: position for position, name in enumerate(long.columns)}
        result = result.sort_index(
            level=1, key=lambda names: names.map(order), sort_remaining=False
        ).reindex(self._tickers, level=0)

        return slice_periods(result, self._start_date, self._end_date)

    @handle_errors
    def get_cash_runway(
        self,
        include_capital_expenditure: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the cash runway of a company: how many months its cash lasts when its operations keep using as
        much cash as they did.

        A company whose operations use more cash than they bring in, such as a young software company or a
        biotechnology company without a product on the market, lives off the cash it raised before. The cash runway
        divides that cash by the amount used per month, and so says how much time there is until new funding or a
        lower use of cash is needed.

        The formula for the Cash Runway is as follows:

        - Monthly Cash Burn = -Operating Cash Flow / Months
        - Cash Runway = Cash and Short Term Investments / Monthly Cash Burn

        Where Operating Cash Flow is that of the cash flow statement over one period, a year by default (the trailing
        four quarters on quarterly data), Months the number of months in that period and Cash and Short Term
        Investments the balance at the end of it. With the capital expenditure included, the Free Cash Flow takes
        the place of the Operating Cash Flow.

        A negative Monthly Cash Burn means that the operations brought in cash. There is then no runway to measure and
        the Cash Runway is NaN.

        The Australian Securities Exchange (ASX) has companies that it admitted under its "commitments test", mostly
        ones with a developing business, publish this measure every quarter, in quarters instead of months: the cash
        and unused finance facilities over the net cash used in operating activities in the latest quarter, or "N/A"
        when the operations brought in cash. Below two quarters they have to explain how they will continue. A burn over
        one quarter of quarterly data follows that window. Two differences
        remain: the short term investments, which can be sold within a year, are included here, and unused facilities
        are not, as the statements do not hold them.

        The runway carries the past forward and is not a forecast. It does not know of a funding round after the
        balance sheet date, of debt that falls due or of a plan to spend more or less, and one large receipt or
        payment can move it a lot, more so over a single quarter.

        For more information, see the following sources:

        - ASX (2020). Listing Rules Appendix 4C, "Quarterly cash flow report for entities subject to Listing Rule
          4.7B", version of 17 July 2020, item 8.5, as filed by for example CurveBeam AI
          (https://announcements.asx.com.au/asxpdf/20241031/pdf/069v698jlh88vm.pdf).
        - ASX (2021). Guidance Note 23, "Quarterly Reports", section 7
          (https://www.asx.com.au/content/dam/asx/rules-guidance-notes-waivers/asx-listing-rules/guidance-notes/gn23-quarterly-reporting.pdf).

        Also known as: runway, months of cash, estimated quarters of funding.

        Args:
            include_capital_expenditure (bool, optional): Whether the cash burn includes the capital expenditure, so
                that it is the negative of the Free Cash Flow. Defaults to False, the operations only.
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods the cash burn is averaged over. The window
                counts calendar periods, so a period without a report makes it NaN. Defaults to None, which
                is 4 on quarterly data (a trailing twelve months) and single years on yearly data. Use 1 on
                quarterly data for the burn of the latest quarter only.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Cash and Short Term Investments, the Monthly Cash Burn and the Cash
            Runway in months.

        Notes:
        - Rivian in the example below shows what the capital expenditure can add: with
        the capital expenditure included, its runway in 2025 is 29.3 months instead of 93.7.
        - A balance of 0 is read as not reported: the Cash and Short Term Investments and the Cash Runway are NaN,
        with a warning naming the ticker, and not a runway of 0 months.
        - When the statements are converted to another currency, the balance is converted at the rate at the end of
        the period and the cash flow at the average rate, which moves the runway a little.
        - Related measure: the defensive interval ratio (`Toolkit.ratios.get_defensive_interval_ratio`) sets the
        liquid assets, receivables included, against all cash expenses as if no revenue came in, so it also has a
        value for a company that uses no cash.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BYND", "RIVN"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2022-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_cash_runway()
        ```

        Which returns:

        |      |                                 |         2022 |         2023 |         2024 |         2025 |
        |:-----|:--------------------------------|-------------:|-------------:|-------------:|-------------:|
        | BYND | Cash and Short Term Investments |  3.09922e+08 |  1.90505e+08 |  1.31913e+08 |  2.0824e+08  |
        | BYND | Monthly Cash Burn               |  2.6687e+07  |  8.98542e+06 |  8.23442e+06 |  1.20776e+07 |
        | BYND | Cash Runway                     | 11.6132      | 21.2016      | 16.0197      | 17.2419      |
        | RIVN | Cash and Short Term Investments |  1.1568e+10  |  9.368e+09   |  7.7e+09     |  6.082e+09   |
        | RIVN | Monthly Cash Burn               |  4.21e+08    |  4.055e+08   |  1.43e+08    |  6.49167e+07 |
        | RIVN | Cash Runway                     | 27.4774      | 23.1023      | 53.8462      | 93.6893      |
        """
        trailing, periods_per_year = self._annual_trailing(trailing)
        months = (trailing or 1) * 12 / periods_per_year

        # A balance of 0 is unknown rather than nothing: the runway would read 0 months.
        cash = unreported_as_missing(
            self._rows(
                self._balance_sheet_statement, "Cash and Short Term Investments"
            ),
            "cash and short term investments",
            "cash runway",
            start_date=self._start_date,
            end_date=self._end_date,
        )
        cash_flow = trailing_sum(
            self._rows(
                self._cash_flow_statement,
                (
                    "Free Cash Flow"
                    if include_capital_expenditure
                    else "Operating Cash Flow"
                ),
            ),
            trailing,
        )

        components = {}
        components["Cash and Short Term Investments"] = cash
        components["Monthly Cash Burn"] = -cash_flow / months
        components["Cash Runway"] = runway_model.get_cash_runway(
            cash_and_short_term_investments=cash,
            monthly_cash_burn=components["Monthly Cash Burn"],
        )

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )
