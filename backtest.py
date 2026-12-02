"""
backtest.py

Forecast accuracy backtesting (S2) — how good is the O4 weighted-moving-
average method, really?

Method: one-step-ahead backtest. For every month except the first 3 in
actuals.csv (the first 3 have no 3-month history to forecast from, so
they're excluded rather than padded or faked), forecast that month using
the SAME weighted-moving-average logic as forecast.py (weights [1, 2, 3])
applied to the 3 real actual months immediately prior - never a
rolled-forward forecast, since real actuals are always available in the
backtest window. Compare each retroactive forecast to the real actual for
that month and compute Mean Absolute Percentage Error (MAPE). With the
full 2019-2024 history this is 69 one-step-ahead forecasts per account
(Apr-2019 through Dec-2024); with a single year of actuals it would be 9.

Reported at two levels:
    - Per-account: which of the 19 accounts does WMA forecast well vs
      poorly (e.g. steady accounts like Rent should have the lowest MAPE;
      noisy ones like Other income should have the highest).
    - Per-P&L-line: Revenue, COGS, Gross Profit, OpEx, EBIT, Non-op, Net
      Income - forecast each line by rolling up that month's per-account
      forecasts (netting Non-op by flow, same pattern as everywhere else
      in this project) and compare to the real P&L line actual.

A known MAPE limitation shows up here: EBIT and Net Income are small
relative to Revenue in the early, thin-margin years (2019's Net Income
margin is ~4%, and one month even dips slightly negative), so the same
dollar forecast miss produces a much larger *percentage* error than it
would against a big-denominator line like Revenue. To keep that from
silently distorting the headline number, the P&L-line MAPE table also
reports a "robust MAPE" that excludes months where a line's actual value
is under 10% of that line's own average absolute value over the backtest
window, and flags how many months got excluded and why.

Outputs:
    - Console: per-account MAPE table (sorted worst to best) + P&L-line
      MAPE table (both standard and robust/near-zero-excluded).
    - data/backtest.csv: account_code, month, actual, forecast, ape
      (ape = absolute percentage error for that account/month, in %).
      P&L-line MAPE is derived from this file (by dashboard.py too) rather
      than stored separately, so there's one source of truth.

Run with:
    python backtest.py
"""

import pandas as pd

WEIGHTS = [1, 2, 3]  # same weights as forecast.py / scenario.py, oldest -> newest

coa = pd.read_csv('data/chart_of_accounts.csv')
actuals = pd.read_csv('data/actuals.csv')

if 'flow' not in coa.columns:
    raise SystemExit(
        "ERROR: chart_of_accounts.csv is missing the 'flow' column.\n"
        "Add a 'flow' column with 'income' or 'cost' for every account, "
        "then run this script again."
    )


def weighted_moving_average(values):
    # values: 3 numbers, oldest first
    return sum(v * w for v, w in zip(values, WEIGHTS)) / sum(WEIGHTS)


coa_idx = coa.set_index('account_code')
accounts = sorted(actuals['account_code'].unique())
all_months = sorted(actuals['month'].unique())

if len(all_months) < 4:
    raise SystemExit(
        f"ERROR: need at least 4 months of actuals to backtest (found "
        f"{len(all_months)}). The first 3 months can't be backtested since "
        f"there's no 3-month history before them."
    )

backtest_months = all_months[3:]  # can't backtest the first 3 months (no prior history)

# ---------- build the per-account, per-month backtest table ----------
backtest_rows = []
for account_code in accounts:
    acct_actuals = (
        actuals[actuals['account_code'] == account_code]
        .sort_values('month')
        .set_index('month')['amount']
    )

    for target_month in backtest_months:
        idx = all_months.index(target_month)
        history = [acct_actuals[all_months[i]] for i in range(idx - 3, idx)]  # real actuals only
        forecast_value = round(weighted_moving_average(history), 2)
        actual_value = acct_actuals[target_month]
        ape = abs(actual_value - forecast_value) / abs(actual_value) * 100 if actual_value else None

        backtest_rows.append({
            'account_code': account_code, 'month': target_month,
            'actual': actual_value, 'forecast': forecast_value, 'ape': round(ape, 2) if ape is not None else None,
        })

backtest_df = pd.DataFrame(backtest_rows)
backtest_df.to_csv('data/backtest.csv', index=False)

# ---------- console: per-account MAPE, worst to best ----------
account_mape = (
    backtest_df.groupby('account_code')['ape'].mean().round(2)
    .rename('mape').reset_index()
)
account_mape = account_mape.merge(coa[['account_code', 'account_name', 'account_type']], on='account_code')
account_mape = account_mape.sort_values('mape', ascending=False)

print(f"\n{'=' * 70}")
print(f"  FORECAST ACCURACY BACKTEST — MAPE per account")
print(f"  Backtested months: {backtest_months[0]} to {backtest_months[-1]} "
      f"({len(backtest_months)} one-step-ahead forecasts per account)")
print(f"{'=' * 70}")
print(f"{'Account':<28}{'Type':<10}{'MAPE':>10}")
print('-' * 70)
for _, r in account_mape.iterrows():
    print(f"{r['account_name']:<28}{r['account_type']:<10}{r['mape']:>9.2f}%")

overall_mape = backtest_df['ape'].mean()
print('-' * 70)
print(f"{'OVERALL (all accounts, all months)':<38}{overall_mape:>9.2f}%")

# ---------- console: P&L-line MAPE ----------
bt_with_pl = backtest_df.merge(coa[['account_code', 'pl_line', 'flow']], on='account_code')


def pl_rollup(df, value_col):
    """df needs pl_line, flow, and value_col columns. Returns the P&L
    waterfall computed from value_col (works for either 'actual' or
    'forecast'), netting Non-op by flow same as everywhere else."""
    pl = df.groupby('pl_line')[value_col].sum()
    revenue = pl.get('Revenue', 0)
    cogs = pl.get('COGS', 0)
    opex = pl.get('OpEx', 0)

    non_op_df = df[df['pl_line'] == 'Non-op']
    non_op_cost = non_op_df.loc[non_op_df['flow'] == 'cost', value_col].sum()
    non_op_income = non_op_df.loc[non_op_df['flow'] == 'income', value_col].sum()
    non_op = non_op_cost - non_op_income

    gross_profit = revenue - cogs
    ebit = gross_profit - opex
    net_income = ebit - non_op
    return {'Revenue': revenue, 'COGS': cogs, 'Gross Profit': gross_profit,
            'OpEx': opex, 'EBIT': ebit, 'Non-op': non_op, 'Net Income': net_income}


PL_LINES = ['Revenue', 'COGS', 'Gross Profit', 'OpEx', 'EBIT', 'Non-op', 'Net Income']

pl_line_ape_rows = []
for month in backtest_months:
    month_data = bt_with_pl[bt_with_pl['month'] == month]
    actual_pl = pl_rollup(month_data, 'actual')
    forecast_pl = pl_rollup(month_data, 'forecast')
    for line in PL_LINES:
        a, f = actual_pl[line], forecast_pl[line]
        ape = abs(a - f) / abs(a) * 100 if a else None
        pl_line_ape_rows.append({'month': month, 'pl_line': line, 'actual': a, 'ape': ape})

pl_line_ape_df = pd.DataFrame(pl_line_ape_rows)
pl_line_mape = pl_line_ape_df.groupby('pl_line')['ape'].mean().round(2)

# Robust MAPE: exclude months where this line's actual is under 10% of its
# own average absolute value over the backtest window - those near-zero-base
# months are where a normal-sized dollar miss turns into a huge % error and
# can single-handedly dominate the average (see module docstring).
robust_rows = []
for line in PL_LINES:
    line_df = pl_line_ape_df[pl_line_ape_df['pl_line'] == line]
    threshold = 0.10 * line_df['actual'].abs().mean()
    kept = line_df[line_df['actual'].abs() >= threshold]
    excluded = line_df[line_df['actual'].abs() < threshold]
    robust_rows.append({
        'pl_line': line, 'robust_mape': round(kept['ape'].mean(), 2),
        'n_excluded': len(excluded), 'excluded_months': list(excluded['month']),
    })
robust_df = pd.DataFrame(robust_rows).set_index('pl_line')

print(f"\n{'=' * 60}")
print("  P&L LINE MAPE")
print(f"{'=' * 60}")
print(f"  {'Line':<16}{'MAPE':>10}{'Robust MAPE':>16}   (excl. near-zero months)")
print('-' * 60)
for line in PL_LINES:
    r = robust_df.loc[line]
    note = f"{r['n_excluded']} excluded: {r['excluded_months']}" if r['n_excluded'] else ""
    print(f"  {line:<16}{pl_line_mape[line]:>9.2f}%{r['robust_mape']:>15.2f}%   {note}")

print(f"\nSaved data/backtest.csv with {len(backtest_df)} rows.")
print("Done.")
