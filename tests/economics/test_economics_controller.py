"""Economics Controller Tests"""

import pytest


def test_get_gross_domestic_product(recorder, economics_module):
    recorder.capture(economics_module.get_gross_domestic_product())
    recorder.capture(economics_module.get_gross_domestic_product(growth=True))
    recorder.capture(
        economics_module.get_gross_domestic_product(growth=True, lag=[1, 2, 3])
    )
    recorder.capture(
        economics_module.get_gross_domestic_product(
            rolling=2, countries=["Netherlands", "Germany"]
        )
    )
    recorder.capture(
        economics_module.get_gross_domestic_product(
            trailing=2, countries=["Netherlands", "Germany"]
        )
    )
    recorder.capture(
        economics_module.get_gross_domestic_product(
            rolling=2, growth=True, countries=["Netherlands", "Germany"]
        )
    )


def test_get_gross_domestic_product_deflator(recorder, economics_module):
    recorder.capture(economics_module.get_gross_domestic_product_deflator())
    recorder.capture(economics_module.get_gross_domestic_product_deflator(growth=True))


def test_get_total_consumption(recorder, economics_module):
    recorder.capture(economics_module.get_total_consumption())
    recorder.capture(economics_module.get_total_consumption(growth=True))


def test_get_total_consumption_to_gdp_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_total_consumption_to_gdp_ratio())
    recorder.capture(economics_module.get_total_consumption_to_gdp_ratio(growth=True))


def test_get_investment(recorder, economics_module):
    recorder.capture(economics_module.get_investment())
    recorder.capture(economics_module.get_investment(growth=True))


def test_get_investment_to_gdp_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_investment_to_gdp_ratio())
    recorder.capture(economics_module.get_investment_to_gdp_ratio(growth=True))


def test_get_fixed_investment(recorder, economics_module):
    recorder.capture(economics_module.get_fixed_investment())
    recorder.capture(economics_module.get_fixed_investment(growth=True))


def test_get_fixed_investment_to_gdp_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_fixed_investment_to_gdp_ratio())
    recorder.capture(economics_module.get_fixed_investment_to_gdp_ratio(growth=True))


def test_get_exports(recorder, economics_module):
    recorder.capture(economics_module.get_exports())
    recorder.capture(economics_module.get_exports(growth=True))


def test_get_exports_to_gdp_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_exports_to_gdp_ratio())
    recorder.capture(economics_module.get_exports_to_gdp_ratio(growth=True))


def test_get_imports(recorder, economics_module):
    recorder.capture(economics_module.get_imports())
    recorder.capture(economics_module.get_imports(growth=True))


def test_get_imports_to_gdp_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_imports_to_gdp_ratio())
    recorder.capture(economics_module.get_imports_to_gdp_ratio(growth=True))


def test_get_current_account_balance(recorder, economics_module):
    recorder.capture(economics_module.get_current_account_balance())
    recorder.capture(economics_module.get_current_account_balance(growth=True))


def test_get_current_account_balance_to_gdp_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_current_account_balance_to_gdp_ratio())
    recorder.capture(
        economics_module.get_current_account_balance_to_gdp_ratio(growth=True)
    )


def test_get_government_debt(recorder, economics_module):
    recorder.capture(economics_module.get_government_debt())
    recorder.capture(economics_module.get_government_debt(growth=True))


def test_get_government_debt_to_gdp_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_government_debt_to_gdp_ratio())
    recorder.capture(economics_module.get_government_debt_to_gdp_ratio(growth=True))


def test_get_government_revenue(recorder, economics_module):
    recorder.capture(economics_module.get_government_revenue())
    recorder.capture(economics_module.get_government_revenue(growth=True))


def test_get_government_revenue_to_gdp_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_government_revenue_to_gdp_ratio())
    recorder.capture(economics_module.get_government_revenue_to_gdp_ratio(growth=True))


def test_get_government_tax_revenue(recorder, economics_module):
    recorder.capture(economics_module.get_government_tax_revenue())
    recorder.capture(economics_module.get_government_tax_revenue(growth=True))


def test_get_government_tax_revenue_to_gdp_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_government_tax_revenue_to_gdp_ratio())
    recorder.capture(
        economics_module.get_government_tax_revenue_to_gdp_ratio(growth=True)
    )


def test_get_government_expenditure(recorder, economics_module):
    recorder.capture(economics_module.get_government_expenditure())
    recorder.capture(economics_module.get_government_expenditure(growth=True))


def test_get_government_expenditure_to_gdp_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_government_expenditure_to_gdp_ratio())
    recorder.capture(
        economics_module.get_government_expenditure_to_gdp_ratio(growth=True)
    )


def test_get_government_deficit(recorder, economics_module):
    recorder.capture(economics_module.get_government_deficit())
    recorder.capture(economics_module.get_government_deficit(growth=True))


def test_get_government_deficit_to_gdp_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_government_deficit_to_gdp_ratio())
    recorder.capture(economics_module.get_government_deficit_to_gdp_ratio(growth=True))
    recorder.capture(
        economics_module.get_government_deficit_to_gdp_ratio(
            countries=["Netherlands", "Germany"], rolling=2
        )
    )


def test_get_trust_in_government(recorder, economics_module):
    recorder.capture(economics_module.get_trust_in_government())
    recorder.capture(economics_module.get_trust_in_government(growth=True))


def test_get_consumer_price_index(recorder, economics_module):
    recorder.capture(economics_module.get_consumer_price_index())
    recorder.capture(economics_module.get_consumer_price_index(growth=True))
    recorder.capture(
        economics_module.get_consumer_price_index(
            countries=["United States"], oecd_source=True, period="monthly"
        )
    )


def test_get_inflation_rate(recorder, economics_module):
    recorder.capture(economics_module.get_inflation_rate())
    recorder.capture(economics_module.get_inflation_rate(growth=True))


def test_get_consumer_confidence_index(recorder, economics_module):
    recorder.capture(economics_module.get_consumer_confidence_index())
    recorder.capture(economics_module.get_consumer_confidence_index(growth=True))


def test_get_business_confidence_index(recorder, economics_module):
    recorder.capture(economics_module.get_business_confidence_index())
    recorder.capture(economics_module.get_business_confidence_index(growth=True))


def test_get_composite_leading_indicator(recorder, economics_module):
    recorder.capture(economics_module.get_composite_leading_indicator())
    recorder.capture(economics_module.get_composite_leading_indicator(growth=True))


def test_get_house_prices(recorder, economics_module):
    recorder.capture(economics_module.get_house_prices())
    recorder.capture(economics_module.get_house_prices(growth=True))
    recorder.capture(
        economics_module.get_house_prices(
            countries=["Netherlands", "Germany"], rolling=2
        )
    )


def test_get_rent_prices(recorder, economics_module):
    recorder.capture(economics_module.get_rent_prices())
    recorder.capture(economics_module.get_rent_prices(growth=True))


def test_get_household_savings_rate(recorder, economics_module):
    recorder.capture(economics_module.get_household_savings_rate())
    recorder.capture(economics_module.get_household_savings_rate(growth=True))


def test_get_household_debt_to_income_ratio(recorder, economics_module):
    recorder.capture(economics_module.get_household_debt_to_income_ratio())
    recorder.capture(economics_module.get_household_debt_to_income_ratio(growth=True))


def test_get_share_prices(recorder, economics_module):
    recorder.capture(economics_module.get_share_prices())
    recorder.capture(economics_module.get_share_prices(growth=True))


def test_get_exchange_rates(recorder, economics_module):
    recorder.capture(economics_module.get_exchange_rates())
    recorder.capture(economics_module.get_exchange_rates(growth=True))


def test_get_money_supply(recorder, economics_module):
    recorder.capture(economics_module.get_money_supply())
    recorder.capture(economics_module.get_money_supply(growth=True))
    recorder.capture(
        economics_module.get_money_supply(
            measure="M2", countries=["Netherlands", "Germany"], rolling=2
        )
    )
    recorder.capture(
        economics_module.get_money_supply(
            measure="M2", countries=["Netherlands", "Germany"], trailing=2
        )
    )


def test_get_central_bank_policy_rate(recorder, economics_module):
    recorder.capture(economics_module.get_central_bank_policy_rate())
    recorder.capture(economics_module.get_central_bank_policy_rate(growth=True))


def test_get_short_term_interest_rate(recorder, economics_module):
    recorder.capture(economics_module.get_short_term_interest_rate())
    recorder.capture(economics_module.get_short_term_interest_rate(growth=True))


def test_get_long_term_interest_rate(recorder, economics_module):
    recorder.capture(economics_module.get_long_term_interest_rate())
    recorder.capture(economics_module.get_long_term_interest_rate(growth=True))


def test_get_renewable_energy(recorder, economics_module):
    recorder.capture(economics_module.get_renewable_energy())
    recorder.capture(economics_module.get_renewable_energy(growth=True))


def test_get_carbon_footprint(recorder, economics_module):
    recorder.capture(economics_module.get_carbon_footprint())
    recorder.capture(economics_module.get_carbon_footprint(growth=True))


def test_get_greenhouse_gas_emissions(recorder, economics_module):
    recorder.capture(economics_module.get_greenhouse_gas_emissions())
    recorder.capture(economics_module.get_greenhouse_gas_emissions(per_capita=True))


def test_get_municipal_waste(recorder, economics_module):
    recorder.capture(economics_module.get_municipal_waste())
    recorder.capture(economics_module.get_municipal_waste(growth=True))


def test_get_municipal_recycling_rate(recorder, economics_module):
    recorder.capture(economics_module.get_municipal_recycling_rate())
    recorder.capture(economics_module.get_municipal_recycling_rate(growth=True))


def test_get_circular_material_use_rate(recorder, economics_module):
    recorder.capture(economics_module.get_circular_material_use_rate())
    recorder.capture(economics_module.get_circular_material_use_rate(growth=True))


def test_get_environmental_taxes(recorder, economics_module):
    recorder.capture(economics_module.get_environmental_taxes())
    recorder.capture(economics_module.get_environmental_taxes(growth=True))


def test_get_energy_intensity(recorder, economics_module):
    recorder.capture(economics_module.get_energy_intensity())
    recorder.capture(economics_module.get_energy_intensity(growth=True))


def test_get_energy_import_dependency(recorder, economics_module):
    recorder.capture(economics_module.get_energy_import_dependency())
    recorder.capture(economics_module.get_energy_import_dependency(growth=True))


def test_get_under_five_mortality_rate(recorder, economics_module):
    recorder.capture(
        economics_module.get_under_five_mortality_rate(
            countries=["Netherlands", "United States"]
        )
    )
    recorder.capture(
        economics_module.get_under_five_mortality_rate(
            countries=["Netherlands", "United States"], growth=True
        )
    )


def test_get_maternal_mortality_ratio(recorder, economics_module):
    recorder.capture(
        economics_module.get_maternal_mortality_ratio(
            countries=["Netherlands", "United States"]
        )
    )
    recorder.capture(
        economics_module.get_maternal_mortality_ratio(
            countries=["Netherlands", "United States"], growth=True
        )
    )


def test_get_women_in_parliament(recorder, economics_module):
    recorder.capture(
        economics_module.get_women_in_parliament(
            countries=["Netherlands", "United States"]
        )
    )
    recorder.capture(
        economics_module.get_women_in_parliament(
            countries=["Netherlands", "United States"], growth=True
        )
    )


def test_get_internet_usage(recorder, economics_module):
    recorder.capture(
        economics_module.get_internet_usage(countries=["Netherlands", "United States"])
    )
    recorder.capture(
        economics_module.get_internet_usage(
            countries=["Netherlands", "United States"], growth=True
        )
    )


def test_get_homicide_rate(recorder, economics_module):
    recorder.capture(
        economics_module.get_homicide_rate(countries=["Netherlands", "United States"])
    )
    recorder.capture(
        economics_module.get_homicide_rate(
            countries=["Netherlands", "United States"], growth=True
        )
    )


def test_get_education_completion_rate(recorder, economics_module):
    recorder.capture(
        economics_module.get_education_completion_rate(countries="United States")
    )
    recorder.capture(
        economics_module.get_education_completion_rate(
            level="primary", countries="United States"
        )
    )


def test_get_electricity_access(recorder, economics_module):
    recorder.capture(
        economics_module.get_electricity_access(
            countries=["Netherlands", "United States"]
        )
    )
    recorder.capture(
        economics_module.get_electricity_access(
            countries=["Netherlands", "United States"], growth=True
        )
    )


def test_get_safe_drinking_water(recorder, economics_module):
    recorder.capture(
        economics_module.get_safe_drinking_water(
            countries=["Netherlands", "United States"]
        )
    )
    recorder.capture(
        economics_module.get_safe_drinking_water(
            countries=["Netherlands", "United States"], growth=True
        )
    )


def test_get_air_pollution(recorder, economics_module):
    recorder.capture(
        economics_module.get_air_pollution(countries=["Netherlands", "United States"])
    )
    recorder.capture(
        economics_module.get_air_pollution(
            countries=["Netherlands", "United States"], growth=True
        )
    )


def test_get_water_stress(recorder, economics_module):
    recorder.capture(
        economics_module.get_water_stress(countries=["Netherlands", "United States"])
    )
    recorder.capture(
        economics_module.get_water_stress(
            countries=["Netherlands", "United States"], growth=True
        )
    )


def test_get_unemployment_rate(recorder, economics_module):
    recorder.capture(economics_module.get_unemployment_rate())
    recorder.capture(economics_module.get_unemployment_rate(growth=True))


def test_get_labour_productivity(recorder, economics_module):
    recorder.capture(economics_module.get_labour_productivity())
    recorder.capture(economics_module.get_labour_productivity(growth=True))


def test_get_unit_labour_costs(recorder, economics_module):
    recorder.capture(economics_module.get_unit_labour_costs())
    recorder.capture(economics_module.get_unit_labour_costs(growth=True, lag=4))


def test_get_job_vacancy_rate(recorder, economics_module):
    recorder.capture(economics_module.get_job_vacancy_rate())
    recorder.capture(economics_module.get_job_vacancy_rate(countries="United States"))


def test_get_income_inequality(recorder, economics_module):
    recorder.capture(economics_module.get_income_inequality())
    recorder.capture(economics_module.get_income_inequality(growth=True))
    recorder.capture(
        economics_module.get_income_inequality(countries="United States", rolling=2)
    )


def test_get_population_statistics(recorder, economics_module):
    recorder.capture(economics_module.get_population_statistics())
    recorder.capture(economics_module.get_population_statistics(growth=True))


def test_get_poverty_rate(recorder, economics_module):
    recorder.capture(economics_module.get_poverty_rate())
    recorder.capture(economics_module.get_poverty_rate(growth=True))


def test_get_gross_domestic_product_real_usd(recorder, economics_module):
    recorder.capture(
        economics_module.get_gross_domestic_product(inflation_adjusted=True, usd=True)
    )
    recorder.capture(
        economics_module.get_gross_domestic_product(
            inflation_adjusted=True, usd=True, growth=True
        )
    )


def test_get_real_gross_domestic_product_per_capita(recorder, economics_module):
    recorder.capture(economics_module.get_real_gross_domestic_product_per_capita())
    recorder.capture(
        economics_module.get_real_gross_domestic_product_per_capita(growth=True)
    )


def test_get_output_gap(recorder, economics_module):
    recorder.capture(economics_module.get_output_gap())
    recorder.capture(economics_module.get_output_gap(growth=True))
    recorder.capture(
        economics_module.get_output_gap(countries=["United States", "Germany", "Japan"])
    )


def test_get_trade_balance(recorder, economics_module):
    recorder.capture(economics_module.get_trade_balance())
    recorder.capture(economics_module.get_trade_balance(growth=True))
    recorder.capture(
        economics_module.get_trade_balance(countries=["United States", "China"])
    )


def test_get_real_effective_exchange_rate(recorder, economics_module):
    recorder.capture(economics_module.get_real_effective_exchange_rate())
    recorder.capture(economics_module.get_real_effective_exchange_rate(growth=True))


def test_get_producer_price_index(recorder, economics_module):
    recorder.capture(economics_module.get_producer_price_index())
    recorder.capture(economics_module.get_producer_price_index(growth=True))
    recorder.capture(
        economics_module.get_producer_price_index(
            countries=["United States", "Germany"], period="yearly"
        )
    )


def test_get_real_interest_rate(recorder, economics_module):
    recorder.capture(economics_module.get_real_interest_rate(period="yearly"))
    recorder.capture(
        economics_module.get_real_interest_rate(period="yearly", growth=True)
    )
    recorder.capture(
        economics_module.get_real_interest_rate(
            countries=["United States", "Germany", "Japan"],
            rate_type="short_term",
            period="yearly",
        )
    )
    recorder.capture(
        economics_module.get_real_interest_rate(
            countries=["United States", "Germany"], gmdb_source=False, period="yearly"
        )
    )


def test_get_misery_index(recorder, economics_module):
    recorder.capture(economics_module.get_misery_index())
    recorder.capture(economics_module.get_misery_index(growth=True))
    recorder.capture(
        economics_module.get_misery_index(
            countries=["United States", "Germany"], gmdb_source=False
        )
    )


def test_get_yield_curve_slope(recorder, economics_module):
    recorder.capture(economics_module.get_yield_curve_slope())
    recorder.capture(economics_module.get_yield_curve_slope(growth=True))
    recorder.capture(
        economics_module.get_yield_curve_slope(
            countries=["United States", "Germany"], gmdb_source=False
        )
    )


def test_get_sovereign_debt_crisis(recorder, economics_module):
    recorder.capture(economics_module.get_sovereign_debt_crisis())
    recorder.capture(economics_module.get_sovereign_debt_crisis(countries="Argentina"))


def test_get_currency_crisis(recorder, economics_module):
    recorder.capture(economics_module.get_currency_crisis())
    recorder.capture(economics_module.get_currency_crisis(countries="Turkey"))


def test_get_banking_crisis(recorder, economics_module):
    recorder.capture(economics_module.get_banking_crisis())
    recorder.capture(
        economics_module.get_banking_crisis(
            countries=["United States", "United Kingdom"]
        )
    )


def test_get_nonfarm_payrolls(recorder, economics_module):
    recorder.capture(economics_module.get_nonfarm_payrolls())
    recorder.capture(economics_module.get_nonfarm_payrolls(growth=True))


def test_get_household_survey(recorder, economics_module):
    recorder.capture(economics_module.get_household_survey())
    recorder.capture(economics_module.get_household_survey(transform="diff"))


def test_get_initial_jobless_claims(recorder, economics_module):
    recorder.capture(economics_module.get_initial_jobless_claims())
    recorder.capture(economics_module.get_initial_jobless_claims(growth=True))
    recorder.capture(
        economics_module.get_initial_jobless_claims(period="monthly", aggregation="max")
    )


def test_get_continuing_jobless_claims(recorder, economics_module):
    recorder.capture(economics_module.get_continuing_jobless_claims())
    recorder.capture(economics_module.get_continuing_jobless_claims(period="monthly"))


def test_get_insured_unemployment_rate(recorder, economics_module):
    recorder.capture(economics_module.get_insured_unemployment_rate())


def test_get_retail_sales(recorder, economics_module):
    recorder.capture(economics_module.get_retail_sales())
    recorder.capture(economics_module.get_retail_sales(growth=True))


def test_get_industrial_production_index(recorder, economics_module):
    recorder.capture(economics_module.get_industrial_production_index())
    recorder.capture(economics_module.get_industrial_production_index(growth=True))


def test_get_capacity_utilization(recorder, economics_module):
    recorder.capture(economics_module.get_capacity_utilization())
    recorder.capture(
        economics_module.get_capacity_utilization(countries="United States")
    )


def test_get_foreign_exchange_reserves(recorder, economics_module):
    recorder.capture(economics_module.get_foreign_exchange_reserves())
    recorder.capture(economics_module.get_reserves_import_cover())


def test_get_housing_starts(recorder, economics_module):
    recorder.capture(economics_module.get_housing_starts())
    recorder.capture(economics_module.get_housing_starts(growth=True))


def test_get_real_personal_income(recorder, economics_module):
    recorder.capture(economics_module.get_real_personal_income())
    recorder.capture(economics_module.get_real_personal_income(growth=True))


def test_get_mortgage_rate_30_year(recorder, economics_module):
    recorder.capture(economics_module.get_mortgage_rate_30_year())
    recorder.capture(economics_module.get_mortgage_rate_30_year(growth=True))


def test_get_recession_indicator(recorder, economics_module):
    recorder.capture(economics_module.get_recession_indicator())
    recorder.capture(economics_module.get_recession_indicator(growth=True))


def test_get_nonfarm_payrolls_requires_fred_api_key():
    from financetoolkit.economics.economics_controller import Economics

    economics = Economics(start_date="2020-01-01", fred_api_key="")

    # @handle_errors swallows the ValueError and returns an empty Series.
    result = economics.get_nonfarm_payrolls()

    assert result.empty


def test_get_export_price_index(recorder, economics_module):
    recorder.capture(economics_module.get_export_price_index())
    recorder.capture(
        economics_module.get_export_price_index(
            countries=["United States", "Japan", "Euro Area"], growth=True, lag=12
        )
    )


def test_get_import_price_index(recorder, economics_module):
    recorder.capture(economics_module.get_import_price_index())
    recorder.capture(
        economics_module.get_import_price_index(
            countries=["United States", "Japan", "Germany"], period="quarterly"
        )
    )


def test_get_purchasing_power(recorder, economics_module):
    countries = ["United States", "Euro Area", "Netherlands", "Japan"]
    purchasing_power = economics_module.get_purchasing_power(
        countries=countries, rounding=8
    )
    prices = economics_module.get_consumer_price_index(
        countries=countries, cumulative=True, rounding=8
    )

    # The purchasing power is the inverse of the growth in prices.
    assert (purchasing_power * prices / 100).stack().tolist() == pytest.approx(
        [1.0] * prices.stack().size, rel=1e-6
    )
    assert purchasing_power.iloc[0].tolist() == pytest.approx([100.0] * 4)

    recorder.capture(purchasing_power)
    recorder.capture(
        economics_module.get_purchasing_power(
            countries=countries + ["Brazil"], overnight_rate=True
        )
    )
    recorder.capture(economics_module.get_purchasing_power(period="yearly"))


def test_get_overnight_rate_cumulative(recorder, economics_module):
    growth = economics_module.get_overnight_rate(cumulative=True)

    assert growth.bfill().iloc[0].tolist() == pytest.approx([1.0] * growth.shape[1])

    recorder.capture(growth)
    recorder.capture(
        economics_module.get_overnight_rate(cumulative=True, period="monthly")
    )


def test_get_government_interest_expenditure(recorder, economics_module):
    recorder.capture(economics_module.get_government_interest_expenditure())
    recorder.capture(
        economics_module.get_government_interest_expenditure(
            countries="United States", period="yearly", growth=True
        )
    )


def test_get_government_interest_expenditure_to_gdp_ratio(recorder, economics_module):
    ratio = economics_module.get_government_interest_expenditure_to_gdp_ratio(
        countries=["United States", "Germany"], period="yearly"
    )

    # General government interest payable is a few percent of GDP, as a decimal.
    assert 0.01 < ratio["United States"].dropna().iloc[-1] < 0.08
    assert 0 < ratio["Germany"].dropna().iloc[-1] < 0.04

    recorder.capture(
        economics_module.get_government_interest_expenditure_to_gdp_ratio()
    )


def test_get_government_interest_expenditure_to_revenue_ratio(
    recorder, economics_module
):
    recorder.capture(
        economics_module.get_government_interest_expenditure_to_revenue_ratio()
    )


def test_get_government_expenditure_by_function(recorder, economics_module):
    expenditure = economics_module.get_government_expenditure_by_function(
        countries="United States"
    )

    assert "Defence" in expenditure["United States"].columns

    recorder.capture(
        economics_module.get_government_expenditure_by_function(
            countries=["United States", "Germany"], functions="Defence,Health"
        )
    )


def test_get_government_expenditure_by_function_to_gdp_ratio(
    recorder, economics_module
):
    defence = economics_module.get_government_expenditure_by_function_to_gdp_ratio(
        countries="United States", functions="Defence"
    )

    # US defence is around 3% of GDP, as a decimal.
    assert 0.02 < defence[("United States", "Defence")].dropna().iloc[-1] < 0.05

    recorder.capture(
        economics_module.get_government_expenditure_by_function_to_gdp_ratio(
            functions="Total"
        )
    )


def test_get_government_expenditure_by_function_refuses_unknown_functions():
    from financetoolkit.economics.economics_controller import Economics

    economics = Economics(start_date="2020-01-01")

    # @handle_errors swallows the ValueError and returns an empty Series.
    assert economics.get_government_expenditure_by_function(
        functions="Space Exploration"
    ).empty


def test_get_outstanding_mortgage_rates(recorder, economics_module):
    recorder.capture(economics_module.get_outstanding_mortgage_rates())
    recorder.capture(economics_module.get_outstanding_mortgage_rates(cumulative=True))
