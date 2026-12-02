import pandas as pd

coa = pd.read_csv('data/chart_of_accounts.csv')
actuals = pd.read_csv('data/actuals.csv')

if 'flow' not in coa.columns:
    raise SystemExit(
        "ERROR: chart_of_accounts.csv is missing the 'flow' column.\n"
        "Add a 'flow' column with 'income' or 'cost' for every account, "
        "then run this script again."
    )

merged = actuals.merge(coa[['account_code', 'pl_line', 'account_name', 'flow']], on='account_code', how='left')

def print_pl(month):
    df = merged[merged['month'] == month]
    pl = df.groupby('pl_line')['amount'].sum()

    revenue      = pl.get('Revenue', 0)
    cogs         = pl.get('COGS', 0)
    opex         = pl.get('OpEx', 0)

    # Non-op mixes income accounts (e.g. Interest income) and cost accounts
    # (Interest expense, Tax expense) - net them by flow instead of summing
    # raw, otherwise income accounts get treated as costs and subtracted.
    non_op_df     = df[df['pl_line'] == 'Non-op']
    non_op_cost   = non_op_df.loc[non_op_df['flow'] == 'cost', 'amount'].sum()
    non_op_income = non_op_df.loc[non_op_df['flow'] == 'income', 'amount'].sum()
    non_op        = non_op_cost - non_op_income

    gross_profit = revenue - cogs
    gross_margin = round(gross_profit / revenue * 100, 1) if revenue else 0
    ebit         = gross_profit - opex
    net_income   = ebit - non_op

    print(f"\n{'='*40}")
    print(f"  P&L Statement — {month}")
    print(f"{'='*40}")
    print(f"  Revenue:         {revenue:>12,.0f}")
    print(f"  COGS:            {cogs:>12,.0f}")
    print(f"  {'─'*30}")
    print(f"  Gross Profit:    {gross_profit:>12,.0f}  ({gross_margin}%)")
    print(f"  OpEx:            {opex:>12,.0f}")
    print(f"  {'─'*30}")
    print(f"  EBIT:            {ebit:>12,.0f}")
    print(f"  Non-operating:   {non_op:>12,.0f}")
    print(f"  {'─'*30}")
    print(f"  Net Income:      {net_income:>12,.0f}")
    print(f"{'='*40}\n")

for month in sorted(merged['month'].unique()):
    print_pl(month)