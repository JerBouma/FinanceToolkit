# Finance Toolkit

The Finance Toolkit gives Claude 1400+ financial metrics calculated transparently from raw financial statements and official data, instead of numbers copied from third-party pages. Every metric shows its formula and the paper, library or data source it is checked against.

It covers financial statements and historical prices, 170+ fundamental ratios, valuation, quality and distress models, 160+ risk and performance metrics, 150+ technical indicators, option pricing and Greeks, bonds and yield curves, portfolio construction, econometrics, and 200+ macroeconomic indicators by country from 50+ official sources such as FRED, the OECD, the IMF, the BIS and the ECB.

## Getting started

The plugin connects Claude to the hosted Finance Toolkit server. On first use, a sign-in page asks for your [Financial Modeling Prep API key](https://www.jeroenbouma.com/fmp) and, optionally, a FRED API key for US macroeconomic data. The keys travel encrypted inside your access token: the server keeps no accounts and never writes your keys to disk.

Ask in plain language, for example:

- "Compare the profitability and valuation of NVIDIA, AMD and Intel over the last five years."
- "How unusual is today's US 10-year yield compared with its history?"
- "Build a risk parity portfolio from SPY, TLT, GLD and VNQ and show its drawdowns."

The included skill tells Claude how to pick indicators, keep answers small and cite the data sources.

## Links

- Documentation: https://www.jeroenbouma.com/projects/financetoolkit/docs
- MCP server: https://www.jeroenbouma.com/projects/financetoolkit/mcp
- Source code and issues: https://github.com/JerBouma/FinanceToolkit
- Privacy: https://www.jeroenbouma.com/privacy#finance-toolkit-mcp-server
