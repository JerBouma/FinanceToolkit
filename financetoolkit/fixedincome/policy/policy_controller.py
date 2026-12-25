"""Policy Rates Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit.economics.helpers import (
    resample_to_period,
    validate_period,
)
from financetoolkit.fixedincome.sources import ecb_model, euribor_model, fed_model
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import InvalidArgumentError, handle_errors
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import finalize_dataset

# ruff: noqa: E501

logger = logger_model.get_logger()


@filter_shown_columns
@track_sources
class PolicyFixedIncome:
    """
    Money market and policy rates: EURIBOR, the European Central Bank rates and the Federal Reserve rates.
    """

    @handle_errors
    def get_euribor_rates(
        self,
        maturities: str | list | None = None,
        nominal: bool = True,
        rounding: int | None = None,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the Euribor rates, short for Euro Interbank Offered Rate: the interest rates at which a panel of
        European banks lend funds to one another in the interbank market.

        The Euro Interbank Offered Rate (Euribor) is the rate at which a panel of European banks lend unsecured funds to
        one another. It answers what banks pay for term funding in euro, and with that what floating-rate mortgages,
        loans and derivatives across the euro area pay, as many of them reset to a Euribor rate plus a margin.

        The European Money Markets Institute (EMMI) determines it every day with a hybrid methodology: each panel bank
        contributes a rate per maturity from its own eligible transactions in the unsecured euro money market, the
        volume-weighted average rate where it has enough of them, and otherwise from transactions in nearby maturities
        or from earlier dates, and EMMI combines the contributions into the Euribor of that maturity. The European
        Central Bank publishes the monthly averages of those fixings for 1, 3, 6 and 12 months, and the real
        (inflation-adjusted) counterpart of the 3-month rate. Like other money market rates, Euribor is a simple annual
        interest rate on an actual/360 day count, as a decimal.

        The longer maturities carry a term premium, but they also reflect where markets expect short rates to go, so the
        curve inverts when rate cuts are expected. Euribor follows the ECB's deposit facility rate closely, with the
        3-month rate moving ahead of policy decisions the market anticipates. Compare it with the ECB's policy rates and
        the euro short-term rate: Euribor is an unsecured rate between banks, so it includes a premium for the credit
        risk of the panel banks, which widens in a banking crisis, as in 2008 and in the euro area debt crisis, when the
        spread of Euribor over the expected policy rate rose sharply.

        The monthly averages smooth the daily fixings, so a change of policy within a month shows partly in that month
        and partly in the next. The rate is a benchmark rather than a traded price, so it says what panel banks pay, not
        what every bank or borrower pays. The real rate deflates the nominal one with inflation and is negative whenever
        inflation runs above it, which tells more about the stance of monetary policy than the nominal rate does. The
        ECB rates and the Federal Reserve rates of the same module, and the corporate borrowing cost, are close
        relatives.

        For more information, see the following source:

        - European Money Markets Institute, Euribor methodology:
          https://www.emmi-benchmarks.eu/benchmarks/euribor/methodology/

        Also known as: euro interbank offered rate, eurozone money market.

        Data source:
        - European Central Bank, Euribor 1-month, 3-month, 6-month and 1-year, historical close, average of observations
          through period (FM/`M.U2.EUR.RT.MM.EURIBOR1MD_.HSTA` to EURIBOR1YD_):
          https://data.ecb.europa.eu/data/datasets/FM

        Args:
            maturities (str | list | None, optional): The maturities to retrieve, as a list or a comma-separated
                string ("1M,3M"). Options are: "1M", "3M", "6M", "1Y", None (all four). Defaults to None.
            nominal (bool, optional): Whether to retrieve the nominal Euribor fixings or their real
                (inflation-adjusted) counterpart. The ECB only publishes a real Euribor for the 3-month maturity, so
                the real rates return that maturity alone and warn about any others that were requested rather than
                silently answering them with a nominal rate. Defaults to True.
            rounding (int | None, optional): Rounding precision for the rates. Defaults to None.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. Defaults to False.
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
            pandas.DataFrame: DataFrame containing the Euribor rates for the specified maturities.

        Notes:
        - The 1, 3, 6 and 12-month rates are monthly averages of the daily fixings, from the European Central Bank,
          as decimals.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2023-12-01', end_date="2025-12-31")

        euribor_rates = fixedincome.get_euribor_rates()
        ```

        Which returns:

        |         |   1-Month |   3-Month |   6-Month |   12-Month |
        |:--------|----------:|----------:|----------:|-----------:|
        | 2023-12 |    0.0386 |    0.0393 |    0.0393 |     0.0368 |
        | 2024-01 |    0.0387 |    0.0393 |    0.0389 |     0.0361 |
        | 2024-02 |    0.0387 |    0.0392 |    0.039  |     0.0367 |
        | 2024-03 |    0.0385 |    0.0392 |    0.0389 |     0.0372 |
        | 2024-04 |    0.0385 |    0.0389 |    0.0384 |     0.037  |
        | 2024-05 |    0.0382 |    0.0381 |    0.0379 |     0.0368 |
        | 2024-06 |    0.0363 |    0.0372 |    0.0371 |     0.0365 |
        | 2024-07 |    0.0362 |    0.0368 |    0.0364 |     0.0353 |
        | 2024-08 |    0.036  |    0.0355 |    0.0342 |     0.0317 |
        | 2024-09 |    0.0344 |    0.0343 |    0.0326 |     0.0294 |
        | 2024-10 |    0.0321 |    0.0317 |    0.03   |     0.0269 |
        | 2024-11 |    0.0307 |    0.0301 |    0.0279 |     0.0251 |
        | 2024-12 |    0.0289 |    0.0282 |    0.0263 |     0.0244 |
        | 2025-01 |    0.0279 |    0.027  |    0.0261 |     0.0253 |
        | 2025-02 |    0.0261 |    0.0252 |    0.0246 |     0.0241 |
        | 2025-03 |    0.024  |    0.0244 |    0.0239 |     0.024  |
        | 2025-04 |    0.0224 |    0.0225 |    0.022  |     0.0214 |
        | 2025-05 |    0.0209 |    0.0209 |    0.0212 |     0.0208 |
        | 2025-06 |    0.0193 |    0.0198 |    0.0205 |     0.0208 |
        | 2025-07 |    0.0189 |    0.0199 |    0.0206 |     0.0208 |
        | 2025-08 |    0.0189 |    0.0202 |    0.0208 |     0.0211 |
        | 2025-09 |    0.019  |    0.0203 |    0.021  |     0.0217 |
        | 2025-10 |    0.0191 |    0.0203 |    0.0211 |     0.0219 |
        | 2025-11 |    0.0191 |    0.0204 |    0.0213 |     0.0222 |
        | 2025-12 |    0.0192 |    0.0205 |    0.0214 |     0.0227 |
        """
        if isinstance(maturities, str):
            maturities = [
                maturity.strip()
                for maturity in maturities.split(",")
                if maturity.strip()
            ]

        maturity_names = {
            "1M": "1-Month",
            "3M": "3-Month",
            "6M": "6-Month",
            "1Y": "12-Month",
        }

        maturities = ["1M", "3M", "6M", "1Y"] if maturities is None else maturities

        collected_rates = {}
        unavailable_real_maturities = []

        for maturity in maturities:
            if maturity not in ["1M", "3M", "6M", "1Y"]:
                logger.error(
                    "Invalid maturity: %s, please choose from 1M, 3M, 6M, 1Y.", maturity
                )
                continue

            # Only the 3-Month Euribor is published as a real rate; the others are left out rather than silently answered with their nominal rate.
            if not nominal and maturity != "3M":
                unavailable_real_maturities.append(maturity)
                continue

            collected_rates[maturity_names[maturity]] = euribor_model.get_euribor_rate(
                maturity=maturity, nominal=nominal
            )

        if unavailable_real_maturities:
            logger.warning(
                "Only the 3-Month Euribor rate is available as a real rate, so no data is "
                "returned for the following maturities: %s.",
                ", ".join(unavailable_real_maturities),
            )

        # Concatenated in one go so that a maturity with a longer history is not truncated to the index of whichever maturity happened to be assigned first.
        euribor_rates = (
            pd.concat(collected_rates, axis=1) if collected_rates else pd.DataFrame()
        )

        return finalize_dataset(
            dataset=euribor_rates,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_errors
    def get_european_central_bank_rates(
        self,
        rate: str | None = None,
        period: str = "daily",
        rounding: int | None = None,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the key interest rates the Governing Council of the ECB sets for the euro
        area: what banks pay to borrow from and receive to deposit with the central bank.

        The key interest rates of the European Central Bank (ECB) are the rates its Governing Council sets for the
        euro area, published by the ECB. They are what banks pay to borrow from the central bank and what they
        receive on money they deposit with it, quoted as simple annual rates. There are three of them:

        - Main refinancing operations (refinancing)
        - Marginal lending facility (lending)
        - Deposit facility (deposit)

        The main refinancing operations (MRO) rate is the interest rate banks
        pay when they borrow money from the ECB for one week. When they do this,
        they have to provide collateral to guarantee that the money will be paid back.
        It was the ECB's headline policy rate while money markets were short of liquidity, as the overnight rates
        traded close to it; with ample excess liquidity it lies above the market rates and matters mostly to the banks
        that still borrow in the weekly operations.

        The marginal lending facility rate is the interest rate banks pay when they
        borrow from the ECB overnight against collateral such as securities. It forms the top
        of the corridor of the key rates: a bank with collateral never has to pay more than this rate for overnight
        money, so it caps the overnight market rates, and banks use the facility little, as a last resort.

        The deposit facility rate is the interest banks receive for depositing money with the
        central bank overnight. It forms the bottom of the corridor of the key rates, with the
        marginal lending rate at the top and the main refinancing rate in between, and the
        Governing Council reviews it, with the other key rates, every six weeks as part of its
        monetary policy. With ample excess liquidity in the banking system the deposit facility
        rate is the rate that steers money markets: the euro short-term rate (€STR) trades just
        below it. The main refinancing rate matters more when banks rely on the ECB's weekly
        operations for funding.

        Read the main refinancing rate against the deposit facility rate: the gap between them is the width of the
        corridor. With ample liquidity the market rates sit near the deposit rate, so a change in the main refinancing
        rate alone says little about the cost of overnight money; it matters for the banks that still borrow in the
        weekly operations.

        Read the marginal lending rate as the ceiling for overnight money of banks with collateral, which is why the
        market rate rarely sits far above it. Because few banks use the facility, the rate mainly marks the top of the
        corridor, and its distance from the deposit rate is the corridor's width.

        Read the deposit facility rate as the rate that steers the overnight market when liquidity is ample, since the
        euro short-term rate trades just below it. A change in it is the main signal of policy, while a market rate
        that moves away from it points to liquidity conditions rather than to a new decision.

        For more information, see the following sources:

        - European Central Bank, Main figures: https://data.ecb.europa.eu/main-figures/

        Also known as: ECB rates, deposit facility rate.

        Data source:
        - European Central Bank, Main refinancing operations, fixed rate tenders (FM/D.U2.EUR.4F.KR.MRR_RT.LEV):
          https://data.ecb.europa.eu/data/datasets/FM
        - European Central Bank, Marginal lending facility rate (FM/D.U2.EUR.4F.KR.MLFR.LEV):
          https://data.ecb.europa.eu/data/datasets/FM
        - European Central Bank, Deposit facility rate (FM/D.U2.EUR.4F.KR.DFR.LEV):
          https://data.ecb.europa.eu/data/datasets/FM

        Args:
            rate (str, optional): The rate to return. Options are: "refinancing" (the main refinancing operations
                rate), "lending" (the marginal lending facility rate), "deposit" (the deposit facility rate), None
                (all rates). Defaults to None.
            period (str, optional): The frequency of the data. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "daily".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the ECB rates.

        Notes:
        - The rates change on the dates the Governing Council's decisions take effect. Weekly, monthly, quarterly
          and yearly data hold the rate in force on the last day of each period, so the latest period shows the
          rate so far.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2023-12-01', end_date="2025-12-31")

        fixedincome.get_european_central_bank_rates()
        ```

        Which returns:

        |            |   Refinancing |   Lending |   Deposit |
        |:-----------|--------------:|----------:|----------:|
        | 2025-12-22 |        0.0215 |     0.024 |      0.02 |
        | 2025-12-23 |        0.0215 |     0.024 |      0.02 |
        | 2025-12-24 |        0.0215 |     0.024 |      0.02 |
        | 2025-12-25 |        0.0215 |     0.024 |      0.02 |
        | 2025-12-26 |        0.0215 |     0.024 |      0.02 |
        | 2025-12-27 |        0.0215 |     0.024 |      0.02 |
        | 2025-12-28 |        0.0215 |     0.024 |      0.02 |
        | 2025-12-29 |        0.0215 |     0.024 |      0.02 |
        | 2025-12-30 |        0.0215 |     0.024 |      0.02 |
        | 2025-12-31 |        0.0215 |     0.024 |      0.02 |
        """
        if rate and rate not in ["refinancing", "lending", "deposit"]:
            raise InvalidArgumentError(
                "Rate must be one of 'refinancing', 'lending' or 'deposit' or left empty for all."
            )

        period = validate_period(
            period,
            ["daily", "weekly", "monthly", "quarterly", "yearly"],
            "ECB rate",
        )

        collected_rates = {}

        if not rate or rate == "refinancing":
            collected_rates["Refinancing"] = ecb_model.get_main_refinancing_operations()
        if not rate or rate == "lending":
            collected_rates["Lending"] = ecb_model.get_marginal_lending_facility()
        if not rate or rate == "deposit":
            collected_rates["Deposit"] = ecb_model.get_deposit_facility()

        # Concatenated in one go so that a rate with a longer history is not truncated to the index of whichever rate happened to be assigned to the frame first.
        ecb_rates = resample_to_period(
            pd.concat(collected_rates, axis=1) if collected_rates else pd.DataFrame(),
            period,
        )

        return finalize_dataset(
            dataset=ecb_rates,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_errors
    def get_federal_reserve_rates(
        self,
        rate: str = "EFFR",
        rounding: int | None = None,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the Federal Reserve rates as published by the Federal Reserve Bank of New York:
        the overnight rates at which US banks and other institutions borrow dollars,
        unsecured or against Treasury collateral.

        The Federal Reserve rates are the overnight reference rates the Federal Reserve Bank of
        New York publishes for the US dollar money markets: what banks and other institutions pay
        to borrow dollars for one night, either unsecured or against Treasury collateral. Each is
        a simple annual rate on an actual/360 day count. There are five of them:

        - Effective Federal Funds Rate (EFFR)
        - Overnight Bank Funding Rate (OBFR)
        - Tri-Party General Collateral Rate (TGCR)
        - Broad General Collateral Rate (BGCR)
        - Secured Overnight Financing Rate (SOFR)

        The Effective Federal Funds Rate (EFFR) is the volume-weighted median of overnight federal funds transactions
        reported in the FR 2420 Report of Selected Money Market Rates. It is unsecured: the federal funds market
        consists of domestic unsecured borrowings in U.S. dollars by depository institutions from other depository
        institutions and certain other entities, primarily government-sponsored enterprises. The Federal Open Market
        Committee sets its target range for this rate.

        The Overnight Bank Funding Rate (OBFR) is the volume-weighted median of overnight federal funds transactions,
        Eurodollar transactions and the domestic deposits reported as "Selected Deposits" in the FR 2420 Report. Like
        the EFFR it is unsecured, and it covers a broader set of bank borrowing: with the Eurodollar deposits it shows
        what banks pay for unsecured overnight dollars at home and abroad. It stays close to the EFFR, so a gap between
        the two points to strain in the funding of banks outside the federal funds market.

        The Tri-Party General Collateral Rate (TGCR) is the volume-weighted median of transaction-level tri-party repo
        data collected from the Bank of New York Mellon: overnight repurchase agreements secured by Treasuries. The
        cash lenders in the tri-party market are mostly money market funds, so it is the rate those funds earn on cash
        lent against Treasuries, and it usually lies close to the rate of the Federal Reserve's overnight reverse
        repurchase facility, the alternative those funds have.

        The Broad General Collateral Rate (BGCR) is the volume-weighted median of the tri-party repo transactions behind
        the TGCR, overnight repurchase agreements secured by Treasuries, plus the GCF Repo transaction data obtained from
        the U.S. Department of the Treasury's Office of Financial Research (OFR). The GCF Repo trades are centrally
        cleared trades between dealers, so the BGCR adds the interdealer market to the TGCR; the two usually lie within a
        few basis points of each other and of SOFR, and a BGCR well above the TGCR shows dealers paying more for cash.

        The Secured Overnight Financing Rate (SOFR) is the volume-weighted median of the transactions behind the BGCR
        plus the bilateral Treasury repo transactions cleared through FICC's DVP service, which the OFR also provides:
        the broadest measure of the cost of borrowing cash overnight against Treasuries.

        SOFR is the US dollar reference rate that replaced dollar LIBOR in loans and derivatives. Being a repo rate,
        it can jump at month and quarter ends and when reserves get scarce, so the
        spread between its 1st and 99th percentiles, or between SOFR and the EFFR, shows strain in
        the repo market.

        Read the EFFR as the unsecured overnight dollar rate that the Federal Open Market Committee targets, so a move
        in its target range shows up here first. A rate that drifts inside or outside the range without a decision
        points to the reserves in the federal funds market rather than to a new policy stance.

        Read the OBFR beside the EFFR: the two are close in normal times, and a gap that opens between them shows
        unsecured funding costs diverging for banks that also borrow in Eurodollar deposits. On its own the OBFR tracks
        the EFFR, so the information lies in the difference.

        Read the TGCR as the rate on overnight cash lent against Treasuries by money market funds, which makes it the
        secured alternative to the Federal Reserve's reverse repurchase facility. A sustained gap above that facility's
        rate points to cash that is scarce for the lenders in the repo market.

        Read the BGCR against the TGCR: the two usually lie within a few basis points, so a BGCR well above the TGCR
        shows dealers paying more for cash than the tri-party market does. Both rates follow the same policy rate, so
        the gap between them is what to read rather than either level.

        For more information, see the following sources:

        - Federal Reserve Bank of New York, Reference Rates: https://www.newyorkfed.org/markets/reference-rates/

        Also known as: Fed rates, federal funds rate, FOMC rate.

        Data source:
        - Federal Reserve Bank of New York, Effective Federal Funds Rate (EFFR):
          https://www.newyorkfed.org/markets/reference-rates/effr
        - Federal Reserve Bank of New York, Overnight Bank Funding Rate (OBFR):
          https://www.newyorkfed.org/markets/reference-rates/obfr
        - Federal Reserve Bank of New York, Tri-Party General Collateral Rate (TGCR):
          https://www.newyorkfed.org/markets/reference-rates/tgcr
        - Federal Reserve Bank of New York, Broad General Collateral Rate (BGCR):
          https://www.newyorkfed.org/markets/reference-rates/bgcr
        - Federal Reserve Bank of New York, Secured Overnight Financing Rate (SOFR):
          https://www.newyorkfed.org/markets/reference-rates/sofr

        Args:
            rate (str): The rate to return. Options are: "EFFR" (Effective Federal Funds Rate), "OBFR" (Overnight
                Bank Funding Rate), "TGCR" (Tri-Party General Collateral Rate), "BGCR" (Broad General Collateral
                Rate), "SOFR" (Secured Overnight Financing Rate). Defaults to "EFFR".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Federal Reserve rates including the rate,
                percentiles, volume and upper and lower bounds.

        Notes:
        - The New York Fed publishes the rates for the prior business day on its website between 8:00 and
          9:00 a.m.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2023-12-01', end_date="2025-12-31")

        effr = fixedincome.get_federal_reserve_rates()

        effr.loc[:, ['Rate', '1st Percentile', '25th Percentile', '75th Percentile', '99th Percentile']]
        ```

        Which returns:

        | Effective Date   |   Rate |   1st Percentile |   25th Percentile |   75th Percentile |   99th Percentile |
        |:-----------------|-------:|-----------------:|------------------:|------------------:|------------------:|
        | 2025-12-17       | 0.0364 |            0.036 |            0.0363 |            0.0365 |            0.0366 |
        | 2025-12-18       | 0.0364 |            0.036 |            0.0364 |            0.0365 |            0.0366 |
        | 2025-12-19       | 0.0364 |            0.036 |            0.0364 |            0.0365 |            0.0365 |
        | 2025-12-22       | 0.0364 |            0.036 |            0.0364 |            0.0365 |            0.0365 |
        | 2025-12-23       | 0.0364 |            0.036 |            0.0363 |            0.0365 |            0.0365 |
        | 2025-12-24       | 0.0364 |            0.036 |            0.0364 |            0.0365 |            0.0365 |
        | 2025-12-26       | 0.0364 |            0.036 |            0.0363 |            0.0365 |            0.0365 |
        | 2025-12-29       | 0.0364 |            0.036 |            0.0363 |            0.0365 |            0.0368 |
        | 2025-12-30       | 0.0364 |            0.036 |            0.0364 |            0.0365 |            0.0368 |
        | 2025-12-31       | 0.0364 |            0.036 |            0.0364 |            0.0365 |            0.0369 |
        """
        rate = rate.upper()

        if rate == "EFFR":
            fed_data = fed_model.get_effective_federal_funds_rate()
        elif rate == "OBFR":
            fed_data = fed_model.get_overnight_banking_funding_rate()
        elif rate == "TGCR":
            fed_data = fed_model.get_tri_party_general_collateral_rate()
        elif rate == "BGCR":
            fed_data = fed_model.get_broad_general_collateral_rate()
        elif rate == "SOFR":
            fed_data = fed_model.get_secured_overnight_financing_rate()
        else:
            raise InvalidArgumentError(
                "Rate must be one of 'EFFR', 'OBFR', 'TGCR', 'BGCR' or 'SOFR'."
            )

        return finalize_dataset(
            dataset=fed_data,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )
