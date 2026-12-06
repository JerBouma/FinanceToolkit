---
name: financial-analysis
description: Use the Finance Toolkit tools to analyse companies, funds, portfolios and economies with transparent financial metrics. Use when the user asks about financial statements, ratios, valuation, risk, returns, technical indicators, options, bonds, yield curves, econometrics or macroeconomic data.
---

# Financial analysis with the Finance Toolkit

## When asked what the plugin can do

When the user asks for a walkthrough or what the plugin can do, keep it to about 250 words plus one example:

1. One opening line: 1400+ metrics calculated from financial statements and official data, with every formula
   documented at https://www.jeroenbouma.com/projects/financetoolkit/docs. Say "1400+"; never give exact or per-tool counts.
2. The areas in plain language, one line each with a question the user could ask, without tool or indicator names:
   - companies: ratios, valuation models, quality and distress scores
   - markets: returns, risk and technical indicators
   - options and bonds
   - portfolios: optimization and backtests
   - economies: rates, inflation, labour markets and central banks
   - econometrics and statistical tests
3. One small live example from one or two calls that answers a real question. Check every figure you state against
   the answer, and name the source and the date of the data. An indexed chart starts at 100 on its base date: pass
   that day as `rebase_to` (e.g. `rebase_to='2025-12-31'`) with a `start_date` on or before it, so the base day is
   the first point.
4. End with three questions to try next, and mention the prompts (`company_analysis`, `financial_strength`,
   `portfolio_check`, `economy_check`, `week_ahead`) as ready-made full analyses.

## Finding the right indicator

- Each tool groups indicators of one kind. Pass the indicator by name, e.g. the `valuation` tool with `indicator='get_price_to_earnings_ratio'`.
- When unsure which tool or indicator fits, call `search_metrics` with what you want to measure. Call it with an exact indicator name (e.g. `get_garch`) to see what it calculates and every parameter with its options and default.
- Up to five indicators of one tool go in one call as a list; each is answered under its own name with the same arguments.

## Inputs

- Company tools take tickers (`'AAPL,ASML.AS'`); country tools take countries (`'United States,Germany'`).
- Quarterly ratios take `trailing=4` for a trailing year; growth on quarterly data takes `lag=4` to compare with a year earlier.
- Compare a company outside the US with its own index through `benchmark_ticker`.
- Don't judge banks and insurers on interest coverage, EBITDA ratios or the Altman Z-score.

## Keeping answers small

- `limit=-5` gives the last five rows of a time series; `show_columns` keeps the named fields; `start_date`, `end_date` and `period` narrow the range.
- `sample='weekly'` keeps one row per week of an indicator calculated on daily data; `period='weekly'` calculates it on weekly data instead.
- `rank=true` ranks tickers or countries per period; `rebase_to='2020'` indexes levels to 100.

## Reading answers

- Rates, ratios and returns are decimal fractions: 0.05 is 5%.
- Read the `_notes` of an answer: they say what was left out, ignored or converted.
- The `_sources` of an answer name its source: the Finance Toolkit for the figures it calculates, else the publisher of
  the data. Mention them when citing figures.
- The server's prompts (`company_analysis`, `financial_strength`, `portfolio_check`, `economy_check`, `week_ahead`) list the calls of a full analysis in order.
