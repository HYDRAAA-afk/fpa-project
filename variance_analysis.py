"""
variance_analysis.py

Budget vs Actuals variance analysis (O3).

Reads data/actuals.csv, data/budget.csv, data/chart_of_accounts.csv and
prints, for each month:
  - A P&L-line-level variance table (Budget | Actual | Variance | Variance %)
  - The top 3 unfavorable accounts driving the biggest negative variances

Favorable/unfavorable logic:
  - Uses a "flow" column on chart_of_accounts.csv, which must be either
    "income" or "cost" for every account:
      - income accounts (Revenue, Interest Income, etc.): actual > budget = favorable
      - cost accounts (COGS, OpEx, Tax Expense, Interest Expense, etc.):
        actual < budget = favorable
  - This is more reliable than guessing from account_type, because
    Non-operating accounts can be either income (e.g. Interest Income)
    or cost (e.g. Tax Expense) - account_type alone can't tell them apart.

Run with:
    python variance_analysis.py
"""

import pandas as pd

coa = pd.read_csv('data/chart_of_accounts.csv')
actuals = pd.read_csv('data/actuals.csv')
budget = pd.read_csv('data/budget.csv')

if 'flow' not in coa.columns:
    raise SystemExit(
        "ERROR: chart_of_accounts.csv is missing the 'flow' column.\n"
        "Add a 'flow' column with 'income' or 'cost' for every account "
        "(see instructions), then run this script again."
    )
if not set(coa['flow'].unique()).issubset({'income', 'cost'}):
    bad = set(coa['flow'].unique()) - {'income', 'cost'}
    raise SystemExit(f"ERROR: 'flow' column has invalid values: {bad}. Use only 'income' or 'cost'.")

# Combine actuals + budget on account_code + month
merged = actuals.merge(
    budget, on=['account_code', 'month'], suffixes=('_actual', '_budget')
)
merged = merged.merge(coa, on='account_code')

merged['variance'] = merged['amount_actual'] - merged['amount_budget']
merged['variance_pct'] = (merged['variance'] / merged['amount_budget'].abs()) * 100


def is_favorable(row):
    if row['flow'] == 'cost':
        return row['variance'] < 0
    return row['variance'] > 0


merged['favorable'] = merged.apply(is_favorable, axis=1)
merged['flag'] = merged['favorable'].map({True: 'F', False: 'U'})

months = sorted(merged['month'].unique())

for month in months:
    month_data = merged[merged['month'] == month]

    summary = (
        month_data.groupby('pl_line')
        .agg(budget=('amount_budget', 'sum'), actual=('amount_actual', 'sum'))
        .reset_index()
    )
    summary['variance'] = summary['actual'] - summary['budget']
    summary['variance_pct'] = (summary['variance'] / summary['budget'].abs()) * 100

    print(f"\n{'=' * 72}")
    print(f"BUDGET vs ACTUALS — {month}")
    print(f"{'=' * 72}")
    print(f"{'P&L Line':<18}{'Budget':>13}{'Actual':>13}{'Variance':>13}{'Var %':>11}")
    print('-' * 72)
    for _, r in summary.iterrows():
        print(f"{r['pl_line']:<18}{r['budget']:>13,.0f}{r['actual']:>13,.0f}"
              f"{r['variance']:>13,.0f}{r['variance_pct']:>10.1f}%")

    unfavorable = month_data[~month_data['favorable']].copy()
    if not unfavorable.empty:
        unfavorable = unfavorable.loc[
            unfavorable['variance'].abs().sort_values(ascending=False).index
        ]
        print("\nTop unfavorable accounts:")
        for _, r in unfavorable.head(3).iterrows():
            print(f"  {r['account_name']:<28} budget {r['amount_budget']:>10,.0f}  "
                  f"actual {r['amount_actual']:>10,.0f}  var {r['variance']:>10,.0f} ({r['flag']})")

print("\nDone.")
