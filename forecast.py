"""
forecast.py

3-month rolling forecast (O4), using a recency-weighted moving average.

Reads data/actuals.csv and forecasts each account forward for the 3 months
immediately following the last actual month (Jan-Mar 2025, given a full
Jan-Dec 2024 actuals file).

Weighted moving average:
    Each forecasted month uses the prior 3 months, weighted [1, 2, 3]
    (oldest to newest) so the most recent month counts 3x as much as the
    oldest of the three. Once actuals run out, the script rolls its own
    forecasts back into the window, so month 2 builds on month 1's
    forecast and month 3 builds on months 1 and 2.

Outputs:
    - Console: a per-account forecast table, then a P&L-line rollup for
      the 3 forecast months (same shape as main.py's P&L statement).
    - data/forecast.csv: account_code, month, amount - same schema as
      actuals.csv/budget.csv so it merges the same way downstream.

Run with:
    python forecast.py
"""

import pandas as pd

WEIGHTS = [1, 2, 3]  # oldest -> newest of the 3 months used per forecast
FORECAST_MONTHS = 3

coa = pd.read_csv('data/chart_of_accounts.csv')
actuals = pd.read_csv('data/actuals.csv')

if 'flow' not in coa.columns:
    raise SystemExit(
        "ERROR: chart_of_accounts.csv is missing the 'flow' column.\n"
        "Add a 'flow' column with 'income' or 'cost' for every account, "
        "then run this script again."
    )


def next_month(month_str):
    period = pd.Period(month_str, freq='M') + 1
    return str(period)


def weighted_moving_average(values):
    # values: 3 numbers, oldest first
    return sum(v * w for v, w in zip(values, WEIGHTS)) / sum(WEIGHTS)


accounts = sorted(actuals['account_code'].unique())
last_month = sorted(actuals['month'].unique())[-1]

forecast_rows = []
account_forecasts = {}  # account_code -> [(month, amount), ...] for the 3 forecast months

for account_code in accounts:
    acct_actuals = actuals[actuals['account_code'] == account_code].sort_values('month')
    history = list(acct_actuals['amount'])[-3:]  # last 3 actual months, oldest first

    if len(history) < 3:
        raise SystemExit(
            f"ERROR: account {account_code} has fewer than 3 months of actuals "
            f"({len(history)} found). Need at least 3 months of history to forecast."
        )

    month_cursor = last_month
    forecasts_for_account = []
    for _ in range(FORECAST_MONTHS):
        forecast_value = round(weighted_moving_average(history), 2)
        month_cursor = next_month(month_cursor)
        forecasts_for_account.append((month_cursor, forecast_value))
        forecast_rows.append({'account_code': account_code, 'month': month_cursor, 'amount': forecast_value})
        history = history[1:] + [forecast_value]  # slide the window forward

    account_forecasts[account_code] = forecasts_for_account

forecast_df = pd.DataFrame(forecast_rows)
forecast_df.to_csv('data/forecast.csv', index=False)

# ---------- console output: per-account table ----------
coa_indexed = coa.set_index('account_code')
forecast_months = [m for m, _ in next(iter(account_forecasts.values()))]

print(f"\n{'=' * 78}")
print(f"  3-MONTH FORECAST — weighted moving average, weights {WEIGHTS}")
print(f"  Forecasting {', '.join(forecast_months)} from actuals through {last_month}")
print(f"{'=' * 78}")
print(f"{'Account':<28}{forecast_months[0]:>16}{forecast_months[1]:>16}{forecast_months[2]:>16}")
print('-' * 78)
for account_code in accounts:
    name = coa_indexed.loc[account_code, 'account_name']
    values = [v for _, v in account_forecasts[account_code]]
    print(f"{name:<28}{values[0]:>16,.0f}{values[1]:>16,.0f}{values[2]:>16,.0f}")

# ---------- console output: P&L-line rollup ----------
forecast_with_pl = forecast_df.merge(coa[['account_code', 'pl_line', 'flow']], on='account_code')

print(f"\n{'=' * 40}")
print("  P&L LINE ROLLUP — FORECAST")
print(f"{'=' * 40}")

for month in forecast_months:
    month_data = forecast_with_pl[forecast_with_pl['month'] == month]
    pl = month_data.groupby('pl_line')['amount'].sum()

    revenue = pl.get('Revenue', 0)
    cogs = pl.get('COGS', 0)
    opex = pl.get('OpEx', 0)

    # Non-op mixes income accounts (Interest income) and cost accounts
    # (Interest expense, Tax expense) - net them by flow instead of summing
    # raw, otherwise income accounts get treated as costs and subtracted.
    non_op_df     = month_data[month_data['pl_line'] == 'Non-op']
    non_op_cost   = non_op_df.loc[non_op_df['flow'] == 'cost', 'amount'].sum()
    non_op_income = non_op_df.loc[non_op_df['flow'] == 'income', 'amount'].sum()
    non_op        = non_op_cost - non_op_income

    gross_profit = revenue - cogs
    gross_margin = round(gross_profit / revenue * 100, 1) if revenue else 0
    ebit = gross_profit - opex
    net_income = ebit - non_op

    print(f"\n  --- {month} ---")
    print(f"  Revenue:         {revenue:>12,.0f}")
    print(f"  COGS:            {cogs:>12,.0f}")
    print(f"  Gross Profit:    {gross_profit:>12,.0f}  ({gross_margin}%)")
    print(f"  OpEx:            {opex:>12,.0f}")
    print(f"  EBIT:            {ebit:>12,.0f}")
    print(f"  Non-operating:   {non_op:>12,.0f}")
    print(f"  Net Income:      {net_income:>12,.0f}")

print(f"\nSaved data/forecast.csv with {len(forecast_df)} rows.")
print("Done.")
