"""
generate_budget.py

Creates data/budget.csv from your existing actuals.csv, using account-type
specific assumptions so the numbers look like a budget that was set BEFORE
the year started (not a copy of actuals).

Logic:
- Revenue accounts   : budget set ~5% below actual on average -> mostly
                        favorable variance (you beat your revenue targets)
- COGS accounts      : budget set ~3% above actual on average -> mostly
                        favorable, but with enough spread that some months
                        overspend
- OpEx accounts      : budget set ~2% above actual on average, wider spread
                        -> realistic mix of over/under
- Non-op accounts    : split by the "flow" column -
                          flow=income (e.g. Interest income): treated like Revenue
                          flow=cost   (e.g. Interest/Tax expense): treated like OpEx

Requires chart_of_accounts.csv to have a "flow" column (income/cost).

Run this ONCE to create data/budget.csv:
    python generate_budget.py
"""

import pandas as pd
import numpy as np

np.random.seed(42)  # reproducible numbers every time you run this

coa = pd.read_csv('data/chart_of_accounts.csv')
actuals = pd.read_csv('data/actuals.csv')

if 'flow' not in coa.columns:
    raise SystemExit(
        "ERROR: chart_of_accounts.csv is missing the 'flow' column.\n"
        "Add a 'flow' column with 'income' or 'cost' for every account, "
        "then run this script again."
    )

merged = actuals.merge(coa[['account_code', 'account_type', 'flow']], on='account_code')

def budget_factor(row):
    account_type, flow = row['account_type'], row['flow']
    if account_type == 'Revenue':
        return np.random.normal(loc=0.95, scale=0.05)
    elif account_type == 'COGS':
        return np.random.normal(loc=1.03, scale=0.06)
    elif account_type == 'OpEx':
        return np.random.normal(loc=1.02, scale=0.07)
    else:  # Non-op: split by flow since it mixes income and cost accounts
        if flow == 'income':
            return np.random.normal(loc=0.95, scale=0.08)
        else:
            return np.random.normal(loc=1.02, scale=0.08)

merged['factor'] = merged.apply(budget_factor, axis=1)
merged['amount'] = (merged['amount'] * merged['factor']).round(2)

budget_df = merged[['account_code', 'month', 'amount']]
budget_df.to_csv('data/budget.csv', index=False)

print(f"Created data/budget.csv with {len(budget_df)} rows.")
print(budget_df.head(10).to_string(index=False))
