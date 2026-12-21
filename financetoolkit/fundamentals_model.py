"""Fundamentals Model"""

from datetime import datetime

import numpy as np
import pandas as pd

from financetoolkit import fmp_model, helpers, normalization_model, yfinance_model
from financetoolkit.cache import policy_model
from financetoolkit.cache.cache_controller import Cache
from financetoolkit.utilities import error_model, logger_model
from financetoolkit.utilities.statistics_model import apply_rounding

logger = logger_model.get_logger()

# How much later than the start date the first Yahoo Finance period may be before the answer says so.
YAHOO_HISTORY_MARGIN_DAYS = 730


@fmp_model.log_server_errors_once()
def collect_financial_statements(
    tickers: str | list[str],
    statement: str = "",
    api_key: str = "",
    quarter: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    rounding: int | None = 4,
    fmp_statement_format: pd.DataFrame = pd.DataFrame(),
    fmp_statistics_format: pd.DataFrame = pd.DataFrame(),
    fiscal_year_adjustments: dict | None = None,
    yf_statement_format: pd.DataFrame = pd.DataFrame(),
    yf_statistics_format: pd.DataFrame = pd.DataFrame(),
    sleep_timer: bool = True,
    user_subscription: str = "Free",
    enforce_source: str | None = None,
    cache: Cache | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict]:
    """
    Retrieves financial statements (balance, income, or cash flow statements) for one or multiple companies,
    and returns DataFrames containing the data.

    Args:
        tickers (str | list[str]): A single ticker or a list of company tickers.
        statement (str): The type of financial statement to retrieve. Must be "balance", "income", or "cashflow".
        api_key (str): API key for FinancialModelingPrep. Required if enforce_source is "FinancialModelingPrep" or None.
        quarter (bool): Whether to retrieve quarterly data. Defaults to False (annual data).
        start_date (str | None): The start date to filter data with (YYYY-MM-DD). Defaults to None.
        end_date (str | None): The end date to filter data with (YYYY-MM-DD). Defaults to None.
        rounding (int | None): The number of decimals to round the final financial statement data to. Defaults to 4.
        fiscal_year_adjustments (dict | None): A registry that collects every reporting period whose
                                               calendar label differs from its fiscal label, keyed by
                                               ticker. Defaults to None.
        fmp_statement_format (pd.DataFrame): Optional DataFrame defining the desired format for FMP statement data.
                                             Defaults to an empty DataFrame.
        fmp_statistics_format (pd.DataFrame): Optional DataFrame defining the desired format for FMP
                                              statistics data.
                                              Defaults to an empty DataFrame.
        yf_statement_format (pd.DataFrame): Optional DataFrame defining the desired format for Yahoo
                                            Finance statement data.
                                            Defaults to an empty DataFrame.
        yf_statistics_format (pd.DataFrame): Optional DataFrame defining the desired format for Yahoo Finance
                                            statistics data. Yahoo Finance only supplies the reporting currency,
                                            which is what the currency conversion needs.
                                            Defaults to an empty DataFrame.
        sleep_timer (bool): Whether to pause execution temporarily if the FMP API rate limit is reached. Defaults to True.
        user_subscription (str): The FMP subscription plan ("Free", "Starter", etc.). Defaults to "Free".
        enforce_source (str): Specifies the data source to use ("FinancialModelingPrep" or "YahooFinance").
                              If "FinancialModelingPrep", only FMP is used. If "YahooFinance", only Yahoo Finance is used.
                              If None (or any other value), FMP is tried first, and Yahoo Finance is used as a fallback.
                              Defaults to None.
        cache (Cache): An incremental cache to serve already retrieved statements from. Statements are cached
                       per ticker and per source, so adding a ticker only requests that one ticker.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, list[str], dict]:
            - financial_statement_total (pd.DataFrame): A DataFrame containing the formatted and rounded financial
              statement data, indexed by ticker, with columns representing periods (annual or quarterly).
            - financial_statement_statistics (pd.DataFrame): A DataFrame containing the raw data used for statistics
              and normalization, indexed by ticker, with columns representing periods.
            - no_data (list[str]): A list of tickers for which no data could be retrieved from any source.
            - fiscal_year_adjustments (dict): The registry of relabelled reporting periods per ticker.
    """

    # Periods sit on the column axis, and the plan changes how many are returned.
    cache_parameters = {
        "statement": statement,
        "quarter": quarter,
        "user_subscription": user_subscription,
    }
    # The provider name as `enforce_source` spells it, also the group key here.
    cache_sources = (
        policy_model.FINANCIAL_MODELING_PREP,
        policy_model.YAHOO_FINANCE,
    )

    # Normalised before the nested workers below capture it, so that they see a dict
    # rather than an Optional they would each have to re-check.
    if fiscal_year_adjustments is None:
        fiscal_year_adjustments = {}

    # With a FinancialModelingPrep key its statements are wanted, so a copy that Yahoo
    # Finance served earlier (e.g. before the key was set, or on a hosted MCP server, which
    # never caches FinancialModelingPrep data) only stands in where FinancialModelingPrep
    # has nothing, as Yahoo Finance itself does when retrieving.
    prefers_fmp = bool(api_key) and enforce_source in [None, "FinancialModelingPrep"]

    def restore_from_cache(
        ticker, sources: tuple[str, ...] = cache_sources
    ) -> tuple[str, pd.DataFrame, list | None] | None:
        """
        Serve a ticker from the cache: the source it came from, the statement and the
        fiscal year adjustments stored alongside it, or None when it is not fully served.
        """
        # Plans only exist when a cache does, so this narrows the type rather than
        # adding a reachable branch.
        if cache is None:
            return None

        for source in sources:
            plan = cache_plans.get(source)

            if plan is None or plan.get_fetch_span(ticker) is not None:
                continue

            cached_statement = plan.cached_frame(ticker)

            if cached_statement is None or cached_statement.empty:
                continue

            # Fiscal year relabelling is a side effect of the fetch, so restore it too.
            adjustments = cache.get(
                source=source,
                dataset="fiscal_year_adjustments",
                entity=ticker,
                parameters=cache_parameters,
            )

            return source, cached_statement, adjustments

        return None

    def worker(ticker):
        """
        Collect one ticker's statement and hand everything back as a record: the
        statement per source that was tried (an empty frame included, since the error
        reporting inspects those), the provider that served it, the fiscal year
        adjustments and whether any data came back. Nothing shared is mutated here, so
        the ordered result list of the pool is the only channel between threads.
        """
        if cache_plans:
            restored = restore_from_cache(
                ticker,
                (
                    (policy_model.FINANCIAL_MODELING_PREP,)
                    if prefers_fmp
                    else cache_sources
                ),
            )

            if restored is not None:
                source, cached_statement, adjustments = restored

                return ticker, {source: cached_statement}, None, adjustments, True

        # Seeded with what earlier statement types already relabelled for this ticker,
        # so the helper merges into the complete entry and the cache stores it whole,
        # exactly as it did when the registry itself was passed down.
        ticker_adjustments = (
            {ticker: list(fiscal_year_adjustments[ticker])}
            if ticker in fiscal_year_adjustments
            else {}
        )
        statements: dict[str, pd.DataFrame] = {}
        financial_statement_data = pd.DataFrame()
        resolved_source = ""
        attempted_fmp = False

        if api_key and enforce_source in [None, "FinancialModelingPrep"]:
            financial_statement_data = fmp_model.get_financial_statement(
                ticker=ticker,
                statement=statement,
                api_key=api_key,
                quarter=quarter,
                start_date=start_date,
                sleep_timer=sleep_timer,
                user_subscription=user_subscription,
                fiscal_year_adjustments=ticker_adjustments,
            )

            statements["FinancialModelingPrep"] = financial_statement_data

            if not financial_statement_data.empty:
                resolved_source = policy_model.FINANCIAL_MODELING_PREP

            attempted_fmp = True

        if enforce_source != "FinancialModelingPrep" and financial_statement_data.empty:
            # The Yahoo Finance fallback is served from the cache when it holds it.
            restored = (
                restore_from_cache(ticker, (policy_model.YAHOO_FINANCE,))
                if prefers_fmp and cache_plans
                else None
            )

            if restored is not None:
                source, cached_statement, adjustments = restored

                return (
                    ticker,
                    {**statements, source: cached_statement},
                    None,
                    adjustments,
                    True,
                )

            financial_statement_data = yfinance_model.get_financial_statement(
                ticker=ticker,
                statement=statement,
                quarter=quarter,
                fallback=attempted_fmp,
                fiscal_year_adjustments=ticker_adjustments,
            )

            statements["YahooFinance"] = financial_statement_data

            if not financial_statement_data.empty:
                resolved_source = policy_model.YAHOO_FINANCE

                # Yahoo Finance holds only the latest statements, which the answer would
                # otherwise show as a history that simply starts late.
                first_period = pd.Period(financial_statement_data.columns.min())

                if (
                    start_date
                    and (first_period.start_time - pd.Timestamp(start_date)).days
                    >= YAHOO_HISTORY_MARGIN_DAYS
                ):
                    fmp_model.report_yahoo_history(
                        len(financial_statement_data.columns),
                        "quarter" if quarter else "annual",
                        str(first_period),
                        start_date,
                    )

        if cache is not None and resolved_source and not financial_statement_data.empty:
            cache.store(
                source=resolved_source,
                dataset="statements",
                entity=ticker,
                data=financial_statement_data,
                start=coverage_start,
                end=coverage_end,
                parameters=cache_parameters,
                date_axis=1,
            )

            if ticker in ticker_adjustments:
                cache.set(
                    source=resolved_source,
                    dataset="fiscal_year_adjustments",
                    entity=ticker,
                    data=ticker_adjustments[ticker],
                    parameters=cache_parameters,
                )

        return (
            ticker,
            statements,
            resolved_source or None,
            ticker_adjustments.get(ticker),
            not financial_statement_data.empty,
        )

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    if statement not in ["balance", "income", "cashflow"]:
        raise ValueError(
            "Please choose either 'balance', 'income', or "
            "cashflow' for the statement parameter."
        )

    if not api_key and enforce_source == "FinancialModelingPrep":
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )

    logger.info("Obtaining %s data for %d ticker(s)", statement, len(ticker_list))
    financial_statement_dict: dict[str, dict[str, pd.DataFrame]] = {
        "FinancialModelingPrep": {},
        "YahooFinance": {},
    }
    fmp_tickers: list[str] = []
    yf_tickers: list[str] = []
    no_data: list[str] = []

    # Coverage needs a concrete range on both ends or the gap never closes.
    coverage_start = start_date or "1900-01-01"
    coverage_end = end_date or datetime.today().strftime("%Y-%m-%d")

    cache_plans = {}

    if cache is not None and cache.enabled:
        for source in cache_sources:
            if enforce_source is not None and enforce_source != source:
                continue

            cache_plans[source] = cache.plan(
                source=source,
                dataset="statements",
                entities=ticker_list,
                start=coverage_start,
                end=coverage_end,
                parameters=cache_parameters,
                date_axis=1,
            )

    # A fault every ticker meets, such as a broken yfinance cache database, is reported once for the call rather than per ticker.  # noqa: E501
    with logger_model.log_each_message_once():
        results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    for ticker, statements, provider, adjustments, has_data in results:
        for source, statement_data in statements.items():
            financial_statement_dict[source][ticker] = statement_data

        if provider == policy_model.FINANCIAL_MODELING_PREP:
            fmp_tickers.append(ticker)
        elif provider == policy_model.YAHOO_FINANCE:
            yf_tickers.append(ticker)

        if adjustments:
            fiscal_year_adjustments[ticker] = adjustments

        if not has_data:
            no_data.append(ticker)

    if fiscal_year_adjustments:
        logger.info(
            "Mapping fiscal year to calendar year for: %s",
            ", ".join(fiscal_year_adjustments.keys()),
        )

    fmp_financial_statements_total = pd.DataFrame()
    yf_financial_statements_total = pd.DataFrame()
    fmp_financial_statement_statistics = pd.DataFrame()
    yf_financial_statement_statistics = pd.DataFrame()

    for source, _ in financial_statement_dict.items():
        financial_statement_dict[source] = error_model.check_for_error_messages(
            dataset_dictionary=financial_statement_dict[source],
            user_subscription=user_subscription,
        )

        # A ticker that returned nothing at all leaves an empty frame behind; keeping it makes the concatenation produce a frame without the (ticker, item) index every step below assumes, which turned an invalid ticker into a raw KeyError.  # noqa: E501
        financial_statement_dict[source] = {
            ticker: statement
            for ticker, statement in financial_statement_dict[source].items()
            if not statement.empty
        }

        if source == "FinancialModelingPrep" and financial_statement_dict[source]:
            fmp_financial_statements = pd.concat(
                financial_statement_dict[source], axis=0
            )

            fmp_financial_statement_statistics = (
                normalization_model.convert_financial_statements(
                    financial_statements=fmp_financial_statements,
                    statement_format=fmp_statistics_format,
                )
            )

            fmp_financial_statements_total = (
                normalization_model.convert_financial_statements(
                    financial_statements=fmp_financial_statements,
                    statement_format=fmp_statement_format,
                )
            )
        elif source == "YahooFinance" and financial_statement_dict[source]:
            # Built before the statements are normalized, since the statistics are keyed by the same periods the raw statement is keyed by.  # noqa: E501
            yf_statistics_per_ticker = {
                ticker: yfinance_model.get_statistics_statement(
                    ticker=ticker,
                    periods=statement.columns,
                    financial_statement=statement,
                )
                for ticker, statement in financial_statement_dict[source].items()
                if not statement.empty
            }
            yf_statistics_per_ticker = {
                ticker: statistics
                for ticker, statistics in yf_statistics_per_ticker.items()
                if not statistics.empty
            }

            yf_financial_statements = pd.concat(
                financial_statement_dict[source], axis=0
            )

            yf_financial_statements_total = (
                (
                    normalization_model.convert_financial_statements(
                        financial_statements=yf_financial_statements,
                        statement_format=yf_statement_format,
                    )
                )
                if not yf_financial_statements.empty
                else pd.DataFrame()
            )

            if yf_statistics_per_ticker and not yf_statistics_format.empty:
                yf_financial_statement_statistics = (
                    normalization_model.convert_financial_statements(
                        financial_statements=pd.concat(
                            yf_statistics_per_ticker, axis=0
                        ),
                        statement_format=yf_statistics_format,
                        adjust_financial_statements=False,
                    )
                )

    if fmp_tickers and yf_tickers:
        logger.info(
            "Acquired %s data from FinancialModelingPrep for: %s",
            statement,
            ", ".join(fmp_tickers),
        )
        logger.info(
            "Acquired %s data from YahooFinance for: %s",
            statement,
            ", ".join(yf_tickers),
        )

    if yf_tickers and not fmp_tickers and enforce_source is None:
        logger.info(
            "No data found using FinancialModelingPrep, this is usually due to Bandwidth "
            "API limits or usage of the Free plan. Therefore data was retrieved from YahooFinance instead for: %s",
            ", ".join(yf_tickers),
        )

    if no_data:
        logger.info(
            "No %s data found for the following tickers: %s",
            statement,
            ", ".join(no_data),
        )

    financial_statement_total = pd.concat(
        [fmp_financial_statements_total, yf_financial_statements_total], axis=0
    )

    # Both sources contribute the reporting currency, so a Toolkit that fell back to Yahoo Finance for part of its tickers still knows the currency of all of them.  # noqa: E501
    financial_statement_statistics = (
        pd.concat(
            [
                statistics
                for statistics in (
                    fmp_financial_statement_statistics,
                    yf_financial_statement_statistics,
                )
                if not statistics.empty
            ],
            axis=0,
        )
        if not (
            fmp_financial_statement_statistics.empty
            and yf_financial_statement_statistics.empty
        )
        else pd.DataFrame()
    )

    try:
        financial_statement_total = financial_statement_total.astype(np.float64)
    except ValueError as error:
        logger.error(
            "Not able to convert DataFrame to float64 due to %s. This could result in"
            "issues when values are zero and is predominantly relevant for "
            "ratio calculations.",
            error,
        )

    if quarter:
        financial_statement_statistics.columns = pd.PeriodIndex(
            financial_statement_statistics.columns, freq="Q"
        )
        financial_statement_total.columns = pd.PeriodIndex(
            financial_statement_total.columns, freq="Q"
        )
    else:
        financial_statement_statistics.columns = pd.PeriodIndex(
            financial_statement_statistics.columns, freq="Y"
        )

        financial_statement_total.columns = pd.PeriodIndex(
            financial_statement_total.columns, freq="Y"
        )

    # Every fetched period is evidence of which items the ticker reports, so the zeros are judged before the
    # periods before the start date are left out.
    financial_statement_total = helpers.unreported_zeros_as_missing(
        financial_statement_total.sort_index(axis=1),
        statement_name={
            "balance": "balance sheet",
            "income": "income statement",
            "cashflow": "cash flow statement",
        }[statement],
        start_date=start_date,
        end_date=end_date,
    )

    financial_statement_statistics = financial_statement_statistics.sort_index(
        axis=1
    ).truncate(before=start_date, after=end_date, axis=1)

    financial_statement_total = financial_statement_total.sort_index(axis=1).truncate(
        before=start_date, after=end_date, axis=1
    )

    # A calendar period that holds the end date can belong to a fiscal period that ends
    # after it (Apple's fiscal 2023 ends in September 2023, so it is not known on 1 January
    # 2023), so the figures of a period ending after the end date are left out.
    if (
        end_date
        and not financial_statement_statistics.empty
        and helpers.PERIOD_END_DATE
        in financial_statement_statistics.index.get_level_values(1)
    ):
        period_ends = financial_statement_statistics.xs(
            helpers.PERIOD_END_DATE, level=1
        ).apply(pd.to_datetime, errors="coerce")
        ends_later = (period_ends > pd.Timestamp(end_date)).reindex(
            index=financial_statement_total.index.get_level_values(0),
            columns=financial_statement_total.columns,
            fill_value=False,
        )
        financial_statement_total = financial_statement_total.mask(
            ends_later.to_numpy(dtype=bool)
        )
        financial_statement_statistics = financial_statement_statistics.mask(
            (period_ends > pd.Timestamp(end_date))
            .reindex(
                index=financial_statement_statistics.index.get_level_values(0),
                columns=financial_statement_statistics.columns,
                fill_value=False,
            )
            .to_numpy(dtype=bool)
        )

    # Columns with no data over the entire period are dropped automatically, also from the
    # statistics: a period every ticker ends after the end date has none left.
    financial_statement_total = financial_statement_total.dropna(axis=1, how="all")
    financial_statement_statistics = financial_statement_statistics.dropna(
        axis=1, how="all"
    )

    # Round the financial statement total if rounding is specified; rounding=None is documented as no rounding at all, and DataFrame.round(None) raises a TypeError.  # noqa: E501
    financial_statement_total = apply_rounding(financial_statement_total, rounding)

    return (
        financial_statement_total,
        financial_statement_statistics,
        no_data,
        fiscal_year_adjustments,
    )
