# Automated FP&A Tool

A Python-based Financial Planning & Analysis system that takes monthly financial data and produces a P&L statement, budget-vs-actuals variance analysis, and a rolling forecast — delivered through an interactive Streamlit dashboard. The entire reporting cycle runs from a single command; no manual spreadsheet work.

---

## What is FP&A?

Financial Planning & Analysis is the finance function responsible for budgeting, forecasting, and explaining business performance to management. The core monthly question an FP&A analyst answers is: *what did we plan, what actually happened, why is there a gap, and what happens next?*

This tool automates that cycle.

---

## Features

**P&L statement** — Reads transaction-level actuals, maps each account to its P&L line via the chart of accounts, and produces a grouped income statement showing Revenue, COGS, Gross Profit, Gross Margin %, OpEx, EBIT, and Net Income for any selected month.

**Budget vs. actuals variance analysis** — Compares actual spend against budget at account level, calculating variance in absolute terms and as a percentage, with automatic flagging of material variances above a defined threshold.

**Rolling forecast** — Projects the next three months using a weighted moving average over recent actuals, giving more weight to recent periods than older ones.

**Forecast backtesting** — Holds back the most recent months of actuals, runs the forecast against prior data only, and measures accuracy using Mean Absolute Percentage Error (MAPE). This validates whether the model is actually reliable rather than assuming it is.

**Scenario planning** — Models best case, base case, and worst case outcomes against adjustable growth assumptions.

**Interactive dashboard** — A Streamlit web app with month selection, KPI cards, trend charts, and the full variance table in one view.

---

## Screenshot

<!-- Add a screenshot of the running dashboard here:
     1. Run the app, take a screenshot
     2. Save it in the repo as dashboard.png
     3. Uncomment the line below -->

<!-- ![FP&A Dashboard](dashboard.png) -->

---

## Tech stack

| Component | Purpose |
|---|---|
| Python 3.14 | Core language |
| pandas | Data manipulation and aggregation |
| numpy | Numerical calculations |
| plotly | Interactive charts |
| streamlit | Web dashboard |
| openpyxl | Excel export |

---

## Project structure

```
fpa_project/
├── data/
│   ├── chart_of_accounts.csv   # Account codes mapped to P&L lines
│   ├── actuals.csv             # Monthly actual figures by account
│   ├── budget.csv              # Monthly budget figures by account
│   ├── forecast.csv            # Generated forecast output
│   ├── backtest.csv            # Forecast accuracy results
│   └── scenario.csv            # Scenario planning output
│
├── main.py                     # P&L statement generation
├── variance_analysis.py        # Budget vs. actuals comparison
├── forecast.py                 # Weighted moving average forecast
├── backtest.py                 # MAPE accuracy validation
├── scenario.py                 # Best/base/worst case modelling
├── dashboard.py                # Streamlit dashboard
├── generate_budget.py          # Budget data generation
└── generate_historical_actuals.py  # Historical data generation
```

---

## Data model

The tool runs on three CSV inputs:

**`chart_of_accounts.csv`** — The structural backbone. Maps every account code to its type and P&L line.

```
account_code, account_name,   account_type, pl_line, notes
4001,         Product sales,  Revenue,      Revenue, Primary income stream
5001,         Raw materials,  COGS,         COGS,    Direct production inputs
6001,         Salaries,       OpEx,         OpEx,    All non-direct staff
```

**`actuals.csv`** — One row per account per month.

```
account_code, month,   amount
4001,         2024-01, 120000
5001,         2024-01, 32000
```

**`budget.csv`** — Identical structure to actuals, holding planned figures.

Accounts follow standard numbering convention: 4000s for Revenue, 5000s for COGS, 6000s for OpEx, 7000s for non-operating items. No subtotals are stored in the data — all aggregation happens in code.

---

## Setup

Clone the repository:

```bash
git clone https://github.com/HYDRAAA-afk/fpa-project.git
cd fpa-project
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

Install dependencies:

```bash
pip install pandas numpy openpyxl plotly streamlit
```

---

## Usage

**Run the dashboard** (recommended):

```bash
streamlit run dashboard.py
```

Opens automatically at `http://localhost:8501`.

**Run individual modules from the terminal:**

```bash
python main.py                # Print P&L for all months
python variance_analysis.py   # Budget vs. actuals report
python forecast.py            # Generate 3-month rolling forecast
python backtest.py            # Check forecast accuracy (MAPE)
python scenario.py            # Run scenario analysis
```

---

## Methodology notes

**Forecasting approach.** The rolling forecast uses a weighted moving average rather than linear regression. For a business with recent step-changes in trajectory, a regression line fitted across all history gets dragged by stale data; a weighted average over recent months responds faster. The weights increase linearly with recency, and each projected month feeds back into the window for the next projection.

**Why backtesting matters.** A forecast without an accuracy measure is an assertion, not an analysis. The MAPE check holds back recent actuals, forecasts them from prior data, and reports how far off the model was. A MAPE above roughly 15–20% signals the model needs tuning before its output should be trusted.

**Sign convention.** All amounts are stored as positive values. Subtraction happens in the P&L formulas rather than in the data, which keeps the CSVs readable and avoids sign errors when adding new accounts.

**Scope.** Single entity, monthly granularity. Multi-entity consolidation, live ERP integration, and a full balance sheet are deliberately out of scope.

---

## Author

Built as a solo portfolio project while studying TY B.Com (Integrated ACCA) at Symbiosis College of Arts and Commerce.# fpa-project
