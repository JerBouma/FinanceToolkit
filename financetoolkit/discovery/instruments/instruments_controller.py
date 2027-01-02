"""Instruments Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit.discovery.instruments import instruments_model
from financetoolkit.discovery.sources.finance_database_model import ASSET_CLASSES
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
)
from financetoolkit.utilities.sources_model import track_sources

# ruff: noqa: E501


@filter_shown_columns
@track_sources
class InstrumentsDiscovery:
    """
    Instruments: the search across all asset classes, the lists of stocks, ETFs, indices, currencies,
    cryptocurrencies and commodities, and the profile, listings and peers of one of them.
    """

    @handle_errors
    def search_instruments(
        self,
        query: str,
        asset_class: str | list[str] | None = None,
        limit: int = 25,
        primary_only: bool = False,
        include_delisted: bool = False,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Find the symbol of a company or other instrument by its name, symbol or identifier.

        The instrument search goes through more than 240,000 stocks, ETFs, indices, currencies, cryptocurrencies and
        commodity futures at once and puts the best match first: an exact symbol, then an exact name, a name that
        starts with the query, a symbol that does, and names that contain its words in any order. Capitals, accents and
        punctuation make no difference, so "loreal" and "L'Oréal" find the same company.

        An ISIN, CUSIP, FIGI, LEI or SEC CIK number is recognised by its shape and finds every listing that has it.

        A company appears once for every exchange it is listed on, and the suffix of the symbol says which listing a row
        is: ASML.AS trades in Amsterdam in euros and ASML on NASDAQ in US dollars. Mutual funds are not part of the
        search, only funds that trade on an exchange.

        Also known as: ticker search, symbol lookup, instrument search.

        Data source:
        - Finance Database, all asset classes: https://github.com/JerBouma/FinanceDatabase

        Args:
            query (str): The name, symbol or identifier to search for, such as "ASML" or "US0378331005".
            asset_class (str | list[str] | None): The asset class or classes to search. Options are: "stocks",
                "etfs", "indices", "currencies", "cryptocurrencies", "commodities". Defaults to None, which
                searches all.
            limit (int): The most instruments to return. Defaults to 25.
            primary_only (bool): Whether to keep only the primary listings of every stock and ETF, which can be
                more than one when it trades on several large exchanges. Defaults to False.
            include_delisted (bool): Whether to include instruments that no longer trade. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Name, Asset Class, Currency and Exchange by symbol, the best match first.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery()

        discovery.search_instruments("ASML", limit=10)
        ```

        Which returns:

        | Symbol   | Name                      | Asset Class   | Currency   | Exchange   |
        |:---------|:--------------------------|:--------------|:-----------|:-----------|
        | ASML     | ASML Holding N.V.         | stocks        | USD        | NMS        |
        | ASMH     | ASML Holding NV ADRhedged | etfs          | USD        | PCX        |
        | ASML.AS  | ASML Holding N.V.         | stocks        | EUR        | AMS        |
        | ASMLF    | ASML Holding N.V.         | stocks        | USD        | PNK        |
        | ASME.F   | ASML Holding N.V.         | stocks        | EUR        | FRA        |
        | ASMF.F   | ASML Holding N.V.         | stocks        | EUR        | FRA        |
        | ASME.BE  | ASML Holding N.V.         | stocks        | EUR        | BER        |
        | ASME.DE  | ASML Holding N.V.         | stocks        | EUR        | GER        |
        | ASME.DU  | ASML Holding N.V.         | stocks        | EUR        | DUS        |
        | ASME.HM  | ASML Holding N.V.         | stocks        | EUR        | HAM        |
        """
        if not isinstance(query, str) or not query.strip():
            raise InvalidArgumentError(
                "Please pass a query to search for, e.g. search_instruments('ASML'), "
                f"not {query!r}."
            )
        if limit < 1:
            raise InvalidArgumentError(f"The limit must be one or more, not {limit}.")
        options = (*ASSET_CLASSES, "commodities")
        asset_classes = (
            list(options)
            if asset_class is None
            else [asset_class] if isinstance(asset_class, str) else asset_class
        )
        for name in asset_classes:
            check_option("asset_class", name, options)

        return instruments_model.search_instruments(
            query=query,
            asset_classes=asset_classes,
            limit=limit,
            primary_only=primary_only,
            include_delisted=include_delisted,
            cache=self._cache,
        )

    @handle_errors
    def get_stock_list(
        self,
        sector: str | list[str] | None = None,
        industry_group: str | list[str] | None = None,
        industry: str | list[str] | None = None,
        country: str | list[str] | None = None,
        exchange: str | list[str] | None = None,
        market_cap_size: str | list[str] | None = None,
        currency: str | list[str] | None = None,
        description: str | None = None,
        primary_only: bool = False,
        include_delisted: bool = False,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        List the stocks of the world by sector, industry, country, exchange and size, the largest companies first.

        The stock list holds over 95,000 listings on more than 80 exchanges, each with the classification of its
        company. Every filter takes one value or a list of values, and a stock has to match all filters. Without any
        filter the list is complete. Every symbol can be loaded into the Toolkit.

        The size is a class rather than an amount: from "Mega Cap" for the largest companies down to "Nano Cap". For
        amounts such as a market capitalization, price or volume, and for filters on them, there is the stock screener.

        A company appears once for every exchange it is listed on. A country is that of the company and not of the
        exchange, so the Dutch companies include ASML on NASDAQ.

        Data source:
        - Finance Database, equities: https://github.com/JerBouma/FinanceDatabase

        Args:
            sector (str | list[str] | None): The sector or sectors, such as "Information Technology".
                Defaults to None, which keeps all.
            industry_group (str | list[str] | None): The industry group or groups, such as "Semiconductors".
                Defaults to None, which keeps all.
            industry (str | list[str] | None): The industry or industries, such as "Banks".
                Defaults to None, which keeps all.
            country (str | list[str] | None): The country or countries of the company, such as "Netherlands".
                Defaults to None, which keeps all.
            exchange (str | list[str] | None): The exchange or exchanges, by Yahoo Finance's code ("AMS"),
                market identifier code ("XAMS") or name ("Euronext Amsterdam", "NASDAQ"). Defaults to None,
                which keeps all.
            market_cap_size (str | list[str] | None): The size or sizes of the company. Options are: "Mega Cap",
                "Large Cap", "Mid Cap", "Small Cap", "Micro Cap", "Nano Cap". Defaults to None, which keeps all.
            currency (str | list[str] | None): The currency or currencies of the listing, such as "EUR".
                Defaults to None, which keeps all.
            description (str | None): Words that all have to be in the description or name, in any order,
                such as "lithography". Defaults to None.
            primary_only (bool): Whether to keep only the primary listings of every company, which can be
                more than one when it trades on several large exchanges. Defaults to False.
            include_delisted (bool): Whether to include instruments that no longer trade, with a Delisted column
                that marks them. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Name, Currency, Sector, Industry Group, Industry, Country, Exchange, Market,
                Market Cap Size and ISIN by symbol.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery()

        stock_list = discovery.get_stock_list(
            industry_group="Semiconductors",
            exchange="Euronext Amsterdam",
        )

        stock_list[["Name", "Industry", "Country", "Market Cap Size"]]
        ```

        Which returns:

        | Symbol   | Name                             | Industry                        | Country     | Market Cap Size   |
        |:---------|:---------------------------------|:--------------------------------|:------------|:------------------|
        | ASML.AS  | ASML Holding N.V.                | Semiconductors & Chip Equipment | Netherlands | Mega Cap          |
        | ASM.AS   | ASM International N.V.           | Semiconductors & Chip Equipment | Netherlands | Large Cap         |
        | BESI.AS  | BE Semiconductor Industries N.V. | Semiconductors & Chip Equipment | Netherlands | Large Cap         |
        """
        return instruments_model.get_instruments(
            "stocks",
            filters={
                "sector": sector,
                "industry_group": industry_group,
                "industry": industry,
                "country": country,
                "exchange": exchange,
                "market_cap": market_cap_size,
                "currency": currency,
            },
            description=description,
            primary_only=primary_only,
            include_delisted=include_delisted,
            cache=self._cache,
        )

    @handle_errors
    def get_etf_list(
        self,
        category_group: str | list[str] | None = None,
        category: str | list[str] | None = None,
        family: str | list[str] | None = None,
        exchange: str | list[str] | None = None,
        currency: str | list[str] | None = None,
        description: str | None = None,
        primary_only: bool = False,
        include_delisted: bool = False,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        List exchange-traded funds by what they invest in, their provider, exchange and currency.

        An exchange-traded fund (ETF) is a fund that trades on an exchange like a stock and usually follows an index. The
        list holds over 30,000 listings of ETFs and other funds, each with the group it belongs to (such as equities or
        fixed income), the category within that group and the family, which is the provider that runs the fund.

        Every filter takes one value or a list of values, and a fund has to match all filters. A fund appears once for
        every exchange it is listed on, and the listings of one fund share an ISIN.

        Data source:
        - Finance Database, ETFs: https://github.com/JerBouma/FinanceDatabase

        Args:
            category_group (str | list[str] | None): The group or groups, such as "Fixed Income".
                Defaults to None, which keeps all.
            category (str | list[str] | None): The category or categories, such as "Developed Markets".
                Defaults to None, which keeps all.
            family (str | list[str] | None): The provider or providers, such as "Vanguard Asset Management".
                Defaults to None, which keeps all.
            exchange (str | list[str] | None): The exchange or exchanges, by Yahoo Finance's code ("AMS"),
                market identifier code ("XAMS") or name ("Euronext Amsterdam", "NASDAQ"). Defaults to None,
                which keeps all.
            currency (str | list[str] | None): The currency or currencies of the listing, such as "EUR".
                Defaults to None, which keeps all.
            description (str | None): Words that all have to be in the description or name, in any order,
                such as "lithography". Defaults to None.
            primary_only (bool): Whether to keep only the primary listings of every fund, which can be
                more than one when it trades on several large exchanges. Defaults to False.
            include_delisted (bool): Whether to include instruments that no longer trade, with a Delisted column
                that marks them. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Name, Currency, Category Group, Category, Family, Exchange and ISIN by symbol.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery()

        etf_list = discovery.get_etf_list(
            family="Vanguard Asset Management",
            exchange="Euronext Amsterdam",
        )

        etf_list[["Name", "Category"]].head(10)
        ```

        Which returns:

        | Symbol   | Name                                                                   | Category          |
        |:---------|:-----------------------------------------------------------------------|:------------------|
        | VUSA.AS  | Vanguard S&P 500 UCITS ETF                                             | Large Cap         |
        | VWCG.AS  | Vanguard FTSE Developed Europe UCITS ETF EUR Accumulation              | Developed Markets |
        | VWRL.AS  | Vanguard FTSE All-World UCITS ETF                                      | Developed Markets |
        | VECP.AS  | Vanguard EUR Corporate Bond UCITS ETF                                  | Corporate Bonds   |
        | VEUR.AS  | Vanguard FTSE Developed Europe UCITS ETF                               | Developed Markets |
        | VETY.AS  | Vanguard EUR Eurozone Government Bond UCITS ETF                        | Government Bonds  |
        | VWCE.AS  | Vanguard FTSE All-World UCITS ETF USD Accumulation                     | Developed Markets |
        | VHYL.AS  | Vanguard FTSE All-World High Dividend Yield UCITS ETF USD Distributing | Developed Markets |
        | VUTY.AS  | Vanguard USD Treasury Bond UCITS ETF                                   | Treasury Bonds    |
        | VNRT.AS  | Vanguard FTSE North America UCITS ETF                                  | Developed Markets |
        """
        return instruments_model.get_instruments(
            "etfs",
            filters={
                "category_group": category_group,
                "category": category,
                "family": family,
                "exchange": exchange,
                "currency": currency,
            },
            description=description,
            primary_only=primary_only,
            include_delisted=include_delisted,
            cache=self._cache,
        )

    @handle_errors
    def get_index_list(
        self,
        category_group: str | list[str] | None = None,
        category: str | list[str] | None = None,
        exchange: str | list[str] | None = None,
        currency: str | list[str] | None = None,
        description: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        List market indices by what they measure, their exchange and currency.

        A market index follows the value of a group of securities, such as the 500 large companies of the S&P 500. The
        list holds over 80,000 indices of stocks, bonds, commodities and strategies. The well-known ones start with a
        caret, such as ^GSPC for the S&P 500 and ^AEX for the Dutch AEX.

        Every filter takes one value or a list of values, and an index has to match all filters. An index itself cannot
        be bought: its level is a calculation, and a fund that follows it is found in the list of ETFs.

        Data source:
        - Finance Database, indices: https://github.com/JerBouma/FinanceDatabase

        Args:
            category_group (str | list[str] | None): The group or groups, such as "Equities".
                Defaults to None, which keeps all.
            category (str | list[str] | None): The category or categories, such as "Large Cap".
                Defaults to None, which keeps all.
            exchange (str | list[str] | None): The exchange or exchanges, by Yahoo Finance's code ("AMS"),
                market identifier code ("XAMS") or name ("Euronext Amsterdam"). Defaults to None,
                which keeps all.
            currency (str | list[str] | None): The currency or currencies of the listing, such as "EUR".
                Defaults to None, which keeps all.
            description (str | None): Words that all have to be in the description or name, in any order,
                such as "lithography". Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Name, Currency, Category Group, Category and Exchange by symbol.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery()

        index_list = discovery.get_index_list(
            category_group="Equities",
            exchange="AMS",
            description="AEX",
        )

        index_list.head(10)
        ```

        Which returns:

        | Symbol   | Name           | Currency   | Category Group   | Category   | Exchange   |
        |:---------|:---------------|:-----------|:-----------------|:-----------|:-----------|
        | AEXDI.AS | AEX DI         | EUR        | Equities         | Equities   | AMS        |
        | AEXGR.AS | AEX GR         | EUR        | Equities         | Equities   | AMS        |
        | AEXNR.AS | AEX NR         | EUR        | Equities         | Equities   | AMS        |
        | AEEXT.AS | AEX EXT        | EUR        | Equities         | Equities   | AMS        |
        | ^AEX     | AEX-INDEX      | EUR        | Equities         | Large Cap  | AMS        |
        | AEXLV.AS | AEX LEVERAGE   | EUR        | Equities         | Trading    | AMS        |
        | AEXSH.AS | AEX SHORT GR   | EUR        | Equities         | Trading    | AMS        |
        | AEXXB.AS | AEX XBEAR GR   | EUR        | Equities         | Trading    | AMS        |
        | AAX.AS   | AEX ALL-SHARE  | EUR        | Equities         | Equities   | AMS        |
        | AEXEG.AS | AEX EQUAL W GR | EUR        | Equities         | Equities   | AMS        |
        """
        return instruments_model.get_instruments(
            "indices",
            filters={
                "category_group": category_group,
                "category": category,
                "exchange": exchange,
                "currency": currency,
            },
            description=description,
            cache=self._cache,
        )

    @handle_errors
    def get_crypto_list(
        self,
        cryptocurrency: str | list[str] | None = None,
        currency: str | list[str] | None = None,
        description: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        List cryptocurrencies with the currency each is priced in.

        A cryptocurrency is a digital asset recorded on a blockchain. The symbol is that of the cryptocurrency followed
        by the currency it is priced in, so BTC-USD is the price of one Bitcoin in US dollars and BTC-EUR the same in
        euros. The list holds over 6,000 of these pairs, and its order says nothing about their size.

        Data source:
        - Finance Database, cryptocurrencies: https://github.com/JerBouma/FinanceDatabase

        Args:
            cryptocurrency (str | list[str] | None): The cryptocurrency or cryptocurrencies by code, such as "BTC".
                Defaults to None, which keeps all.
            currency (str | list[str] | None): The currency or currencies the price is in, such as "EUR".
                Defaults to None, which keeps all.
            description (str | None): Words that all have to be in the description or name, in any order,
                such as "lithography". Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Name, Cryptocurrency and Currency by symbol.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery()

        discovery.get_crypto_list(cryptocurrency=["BTC", "ETH"], currency=["USD", "EUR"])
        ```

        Which returns:

        | Symbol   | Name         | Cryptocurrency   | Currency   |
        |:---------|:-------------|:-----------------|:-----------|
        | BTC-EUR  | Bitcoin EUR  | BTC              | EUR        |
        | BTC-USD  | Bitcoin USD  | BTC              | USD        |
        | ETH-EUR  | Ethereum EUR | ETH              | EUR        |
        | ETH-USD  | Ethereum USD | ETH              | USD        |
        """
        return instruments_model.get_instruments(
            "cryptocurrencies",
            filters={
                "cryptocurrency": cryptocurrency,
                "currency": currency,
            },
            description=description,
            cache=self._cache,
        )

    @handle_errors
    def get_forex_list(
        self,
        base_currency: str | list[str] | None = None,
        quote_currency: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        List currency pairs by the currency that is priced and the currency it is priced in.

        A currency pair is the price of one unit of the base currency in the quote currency: EURUSD=X is the price of one
        euro in US dollars, and a rise means the euro became stronger. The list holds over 2,500 pairs.

        Data source:
        - Finance Database, currencies: https://github.com/JerBouma/FinanceDatabase

        Args:
            base_currency (str | list[str] | None): The currency or currencies that are priced, such as "EUR".
                Defaults to None, which keeps all.
            quote_currency (str | list[str] | None): The currency or currencies the price is in, such as "USD".
                Defaults to None, which keeps all.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Name, Base Currency and Quote Currency by symbol.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery()

        discovery.get_forex_list(base_currency="EUR", quote_currency=["USD", "GBP", "JPY", "CHF"])
        ```

        Which returns:

        | Symbol   | Name    | Base Currency   | Quote Currency   |
        |:---------|:--------|:----------------|:-----------------|
        | EURCHF=X | EUR/CHF | EUR             | CHF              |
        | EURGBP=X | EUR/GBP | EUR             | GBP              |
        | EURJPY=X | EUR/JPY | EUR             | JPY              |
        | EURUSD=X | EUR/USD | EUR             | USD              |
        """
        return instruments_model.get_instruments(
            "currencies",
            filters={
                "base_currency": base_currency,
                "quote_currency": quote_currency,
            },
            cache=self._cache,
        )

    @handle_errors
    def get_commodity_list(
        self,
        category: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        List the commodity futures that have a daily price history, by category.

        A commodity future is a contract to buy or sell a raw material, such as crude oil, gold or wheat, at a fixed price
        on a later date. Each symbol follows the contract that expires first and moves to the next one when it does, so
        a jump in the price on such a day is a change of contract and not a return.

        The currency says what a price is in, where USX is US cents: a corn price of 450 is 4.50 US dollars per bushel.

        Data source:
        - Yahoo Finance, Commodities: https://finance.yahoo.com/markets/commodities/

        Args:
            category (str | None): The category to keep. Options are: "Energy", "Precious Metals", "Industrial
                Metals", "Grains and Oilseeds", "Softs", "Livestock", "Dairy". Defaults to None, which keeps all.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Name, Category, Currency and Exchange by symbol.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery()

        discovery.get_commodity_list(category="Energy")
        ```

        Which returns:

        | Symbol   | Name                    | Category   | Currency   | Exchange   |
        |:---------|:------------------------|:-----------|:-----------|:-----------|
        | CL=F     | Crude Oil (WTI)         | Energy     | USD        | NYMEX      |
        | BZ=F     | Brent Crude Oil         | Energy     | USD        | NYMEX      |
        | NG=F     | Natural Gas (Henry Hub) | Energy     | USD        | NYMEX      |
        | QG=F     | E-mini Natural Gas      | Energy     | USD        | NYMEX      |
        | TTF=F    | Natural Gas (Dutch TTF) | Energy     | EUR        | NYMEX      |
        | RB=F     | Gasoline (RBOB)         | Energy     | USD        | NYMEX      |
        | HO=F     | Heating Oil             | Energy     | USD        | NYMEX      |
        """
        return instruments_model.get_commodity_list(category)

    @handle_errors
    def get_instrument_categories(
        self,
        asset_class: str = "stocks",
        category: str | None = None,
        sector: str | list[str] | None = None,
        country: str | list[str] | None = None,
        category_group: str | list[str] | None = None,
        primary_only: bool = False,
        include_delisted: bool = False,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Count the instruments per sector, industry, country, exchange or other category.

        The counts show how the instruments of an asset class are divided, such as the number of stocks per sector, and
        at the same time which values the filters of the lists take. A selection narrows what is counted: the
        industries within one sector, or the sectors of one country.

        Listings are counted rather than companies, so a company on ten exchanges counts ten times. Instruments without
        a value for the category are left out, also from the total the shares are based on.

        The formula is as follows:

        - Share = Instruments / sum(Instruments)

        Data source:
        - Finance Database, all asset classes: https://github.com/JerBouma/FinanceDatabase

        Args:
            asset_class (str): The asset class. Options are: "stocks", "etfs", "indices", "currencies",
                "cryptocurrencies". Defaults to "stocks".
            category (str | None): The category to count by. Options are: for stocks "sector",
                "industry_group", "industry", "country", "market_cap_size", "exchange", "market", "currency"; for
                ETFs "category_group", "category", "family", "exchange", "currency"; for indices
                "category_group", "category", "exchange", "currency"; for currencies "base_currency",
                "quote_currency"; for cryptocurrencies "cryptocurrency", "currency". Defaults to None, which
                is the first one of the asset class.
            sector (str | list[str] | None): The sector or sectors of the stocks to count, such as "Energy".
                Defaults to None, which keeps all.
            country (str | list[str] | None): The country or countries of the stocks to count, such as "Japan".
                Defaults to None, which keeps all.
            category_group (str | list[str] | None): The group or groups of the ETFs or indices to count, such as
                "Equities". Defaults to None, which keeps all.
            primary_only (bool): Whether to keep only the primary listings of every stock and ETF, which can be
                more than one when it trades on several large exchanges. Defaults to False.
            include_delisted (bool): Whether to include instruments that no longer trade. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The number of Instruments and their Share by value, the most first.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery()

        discovery.get_instrument_categories("stocks", "industry_group", country="Netherlands")
        ```

        Which returns:

        | Industry Group                     |   Instruments |      Share |
        |:-----------------------------------|--------------:|-----------:|
        | Industrial Goods                   |            78 | 0.102497   |
        | Basic Materials                    |            64 | 0.0840999  |
        | Semiconductors                     |            63 | 0.0827858  |
        | Pharma, Biotech & Life Sciences    |            60 | 0.0788436  |
        | Investing, Lending & Payments      |            52 | 0.0683311  |
        | Business Services                  |            43 | 0.0565046  |
        | Banking                            |            41 | 0.0538765  |
        | Food, Drinks & Tobacco             |            41 | 0.0538765  |
        | Media, Entertainment & Internet    |            32 | 0.0420499  |
        | Energy Production & Services       |            31 | 0.0407359  |
        | Software & IT Services             |            30 | 0.0394218  |
        | Health Care Equipment & Providers  |            28 | 0.0367937  |
        | Insurance                          |            28 | 0.0367937  |
        | Staples Retail                     |            28 | 0.0367937  |
        | Transport & Logistics              |            23 | 0.0302234  |
        | Automotive                         |            20 | 0.0262812  |
        | Leisure & Consumer Services        |            18 | 0.0236531  |
        | REITs                              |            18 | 0.0236531  |
        | Telecommunications                 |            16 | 0.021025   |
        | Real Estate Development & Services |            12 | 0.0157687  |
        | Utilities                          |            12 | 0.0157687  |
        | Retail                             |            10 | 0.0131406  |
        | Hardware & Electronics             |             9 | 0.0118265  |
        | Consumer Goods & Apparel           |             4 | 0.00525624 |
        """
        check_option("asset_class", asset_class, tuple(ASSET_CLASSES))
        categories = {
            # The size is named after what it is, as an amount is something else.
            "market_cap_size" if column == "market_cap" else column: column
            for column in instruments_model.CATEGORIES[asset_class]
        }
        if category is None:
            category = next(iter(categories))
        check_option("category", category, tuple(categories))

        filters = {
            "sector": sector,
            "country": country,
            "category_group": category_group,
        }
        for name, value in filters.items():
            if value is not None and name not in categories:
                raise InvalidArgumentError(
                    f"The {asset_class} have no {name}. Please leave it out, or pass another "
                    "asset_class."
                )

        return instruments_model.get_instrument_categories(
            asset_class,
            categories[category],
            filters=filters,
            primary_only=primary_only,
            include_delisted=include_delisted,
            cache=self._cache,
        )

    @handle_errors
    def get_instrument_profile(
        self,
        symbols: str | list[str],
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Show what an instrument is: its description, classification, listing and identifiers.

        The profile brings together everything known about a stock, ETF, index, currency or cryptocurrency that does not
        change by the day. For a company that is its business, sector, industry, country, city, website, size and
        exchange, and the identifiers other systems use for it: the ISIN, CUSIP, FIGI, LEI and the SEC's CIK number.

        Instruments of different asset classes can be compared side by side, where a field that one of them does not
        have is empty.

        Data source:
        - Finance Database, all asset classes: https://github.com/JerBouma/FinanceDatabase

        Args:
            symbols (str | list[str]): The symbol or symbols, such as "ASML.AS" or ["ASML.AS", "BTC-USD"].
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The fields as rows, with a column per symbol.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery()

        profile = discovery.get_instrument_profile(["ASML.AS", "VUSA.AS"])

        profile.drop("Summary")
        ```

        Which returns:

        |                  | ASML.AS                         | VUSA.AS                    |
        |:-----------------|:--------------------------------|:---------------------------|
        | Asset Class      | stocks                          | etfs                       |
        | Name             | ASML Holding N.V.               | Vanguard S&P 500 UCITS ETF |
        | Currency         | EUR                             | EUR                        |
        | Sector           | Information Technology          |                            |
        | Industry Group   | Semiconductors                  |                            |
        | Industry         | Semiconductors & Chip Equipment |                            |
        | Exchange         | AMS                             | AMS                        |
        | MIC              | XAMS                            | XAMS                       |
        | Market           | Euronext Amsterdam              |                            |
        | Country          | Netherlands                     |                            |
        | City             | Veldhoven                       |                            |
        | Zip Code         | 5504 DR                         |                            |
        | Website          | http://www.asml.com             |                            |
        | Market Cap Size  | Mega Cap                        |                            |
        | ISIN             | NL0010273215                    | IE00B3XXRP09               |
        | FIGI             | BBG000C1HT47                    |                            |
        | Composite FIGI   | BBG000C1HSN8                    |                            |
        | Share Class FIGI | BBG001S7Q066                    |                            |
        | CIK              | 0000937966                      |                            |
        | LEI              | 724500Y6DUVHQD6OXN27            |                            |
        | Delisted         | False                           | False                      |
        | Primary Listing  | True                            | True                       |
        | Listings         | 19                              | 10                         |
        | Category Group   |                                 | Equities                   |
        | Category         |                                 | Large Cap                  |
        | Family           |                                 | Vanguard Asset Management  |
        """
        return instruments_model.get_instrument_profile(
            [symbols] if isinstance(symbols, str) else symbols, cache=self._cache
        )

    @handle_errors
    def get_listings(
        self,
        symbol: str,
        include_delisted: bool = False,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        List every exchange a stock or ETF trades on, with the symbol and currency of each listing.

        One security can trade in several places at once: ASML in Amsterdam in euros, on NASDAQ in US dollars and on a
        number of German exchanges. All are the same share, so after conversion their prices are close to each other,
        while the volume and the trading hours differ. This is the place to find the listing in your own currency, or
        the home listing of a symbol.

        Two listings belong together when they share an ISIN, which identifies a security, or a share class FIGI, which
        identifies a share class across countries. Depositary receipts have an ISIN of their own, so they are usually not
        among the listings of the share they stand for.

        Data source:
        - Finance Database, equities and ETFs: https://github.com/JerBouma/FinanceDatabase

        Args:
            symbol (str): One of the listings, such as "ASML.AS".
            include_delisted (bool): Whether to include listings that no longer trade. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Name, Currency, Exchange, Market, ISIN and Share Class FIGI by symbol, the listing
                asked for first.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery()

        discovery.get_listings("ASML.AS", show_columns=["Currency", "Exchange", "Market"])
        ```

        Which returns:

        | Symbol   | Currency   | Exchange   | Market                    |
        |:---------|:-----------|:-----------|:--------------------------|
        | ASML.AS  | EUR        | AMS        | Euronext Amsterdam        |
        | ASML     | USD        | NMS        | NASDAQ Global Select      |
        | ASMLF    | USD        | PNK        | OTC Markets               |
        | ASME.F   | EUR        | FRA        | Frankfurt Stock Exchange  |
        | ASME.BE  | EUR        | BER        | Berlin Stock Exchange     |
        | ASME.DE  | EUR        | GER        | XETRA                     |
        | ASME.DU  | EUR        | DUS        | Dusseldorf Stock Exchange |
        | ASME.HM  | EUR        | HAM        | Hamburg Stock Exchange    |
        | ASME.MU  | EUR        | MUN        | Munich Stock Exchange     |
        | ASME.SG  | EUR        | STU        | Stuttgart Stock Exchange  |
        | ASME.TI  | EUR        | TLO        | EuroTLX                   |
        | ASML.VI  | EUR        | VIE        | Vienna Stock Exchange     |
        | ASML.WA  | PLN        | WSE        | Warsaw Stock Exchange     |
        | 1ASML.MI | EUR        | MIL        | Borsa Italiana            |
        | ASMLN.MX | MXN        | MEX        | Mexico Stock Exchange     |
        """
        return instruments_model.get_listings(
            symbol, include_delisted=include_delisted, cache=self._cache
        )

    @handle_errors
    def get_similar_stocks(
        self,
        symbol: str,
        same_country: bool = False,
        limit: int = 10,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Find the peers of a company: those in the same industry and closest to it in size.

        Peers are the companies to compare a valuation or a margin with, as they are in the same business. Companies of
        the same size class come first, then those one class larger or smaller, and so on. Among companies of an equal
        size those of the same country lead. Every company appears once, whatever the number of its listings and
        depositary receipts.

        The industry comes from a classification with 75 industries, which is broad: the semiconductor industry holds
        chip designers as well as the makers of the machines, so a selection by hand of the result can be better.

        Data source:
        - Finance Database, equities: https://github.com/JerBouma/FinanceDatabase

        Args:
            symbol (str): One of the listings of the company, such as "ASML.AS".
            same_country (bool): Whether to keep only companies of the same country. Defaults to False.
            limit (int): The most companies to return. Defaults to 10.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Name, Currency, Sector, Industry Group, Industry, Country, Exchange, Market,
                Market Cap Size and ISIN by symbol.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery()

        peers = discovery.get_similar_stocks("ASML.AS")

        peers[["Name", "Country", "Market Cap Size"]]
        ```

        Which returns:

        | Symbol    | Name                                               | Country       | Market Cap Size   |
        |:----------|:---------------------------------------------------|:--------------|:------------------|
        | INTC      | Intel Corporation                                  | United States | Mega Cap          |
        | NVDA      | NVIDIA Corporation                                 | United States | Mega Cap          |
        | AMD       | Advanced Micro Devices, Inc.                       | United States | Mega Cap          |
        | LRCX      | Lam Research Corporation                           | United States | Mega Cap          |
        | TXN       | Texas Instruments Incorporated                     | United States | Mega Cap          |
        | AMAT      | Applied Materials, Inc.                            | United States | Mega Cap          |
        | AVGO      | Broadcom Inc.                                      | United States | Mega Cap          |
        | MU        | Micron Technology, Inc.                            | United States | Mega Cap          |
        | 2330.TW   | Taiwan Semiconductor Manufacturing Company Limited | Taiwan        | Mega Cap          |
        | 000660.KS | SK hynix Inc.                                      | South Korea   | Mega Cap          |
        """
        if limit < 1:
            raise InvalidArgumentError(f"The limit must be one or more, not {limit}.")

        return instruments_model.get_similar_stocks(
            symbol, same_country=same_country, limit=limit, cache=self._cache
        )
