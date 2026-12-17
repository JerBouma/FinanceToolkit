---
name: get-started
description: Sets up and explains the Finance Toolkit plugin, covering what it can calculate, the sign-in with a Financial Modeling Prep API key and how to ask for an analysis. Use when the user first installs the plugin or asks what it can do.
---

# Get started with the Finance Toolkit

The Finance Toolkit calculates financial figures with open-source, documented code and returns them with notes that say what was converted, left out or missing. The model explains the result; it does not do the arithmetic.

## Sign in

1. The first call opens a sign-in page. It asks for the user's own Financial Modeling Prep (FMP) API key. A free key works for many methods; some need a paid FMP plan, and an answer then says so.
2. The key is entered once. The server keeps no accounts and writes no keys to disk.
3. If a call says a key is required or invalid, ask the user to sign in again through the plugin.

## What to offer

Ask what the user wants to know and suggest one of these starting points:

- A company: earnings, margins, cash flow, returns on capital, debt, valuation against its own history and its peers (skill `company-analysis`).
- Financial strength of one or more companies, including banks and insurers (skill `financial-strength`).
- A portfolio: risk, diversification and fit of candidate holdings (skill `portfolio-check`).
- An economy or a comparison of countries (skill `economy-check`).
- The events of a coming week (skill `week-ahead`).
- Anything else: search the available metrics by name or by what they measure, then call the matching tool.

## How to work with the answers

- Read the `_notes` of every answer before using it. They say what was cut, ignored, converted or missing, and they must be acted on.
- Rates, ratios and returns are decimals: 0.041 means 4.1%.
- State the period each figure covers (the fiscal quarter or year, or the date range) and its currency.
- Companies outside the US are compared with their own home index through the benchmark ticker, not the US default.
- Banks and insurers are not judged on interest coverage, EBITDA ratios or the Altman Z-Score; say why.

## Limits

The plugin only reads data and calculates. It does not trade, move money or give personal investment advice, and nothing it returns is a recommendation. Data comes from the publishers named in each answer and can be delayed or revised.
