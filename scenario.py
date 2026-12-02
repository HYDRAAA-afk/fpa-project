"""
scenario.py

Best / Base / Worst case scenario planning (S1), built on top of the O4
weighted-moving-average forecast.

How each case is built:
    Base case  = the O4 forecast, unchanged (weighted moving average,
                 weights [1, 2, 3], same as forecast.py).
    Best/Worst = the base forecast adjusted by that ACCOUNT's own
                 historical volatility - the standard deviation of its
                 month-to-month % change across the 12 actual months.
                 A steady account (e.g. Rent) barely moves between best
                 and worst; a noisy one (e.g. Other income) gets a wider
                 band. The swing is applied in the favorable direction
                 for "best" and the unfavorable direction for "worst",
                 using the same flow column (income/cost) that
                 variance_analysis.py uses:
                     income accounts: best = higher, worst = lower
                     cost accounts:   best = lower,  worst = higher

    Only Revenue, COGS, and OpEx accounts flex. Non-op accounts (Interest
    expense/income, Tax expense) use the base forecast in all 3 scenarios
    - they're mostly fixed or contractual, not something that swings with
    a "good/bad" business outcome.

    The band also widens the further out the forecast goes (month 3 is
    less certain than month 1), scaled by sqrt(months ahead) - the same
    reason a 30-day weather forecast is less precise than tomorrow's:
    uncertainty compounds over time.

Outputs:
    - Console: per-account volatility summary, then a P&L-line rollup
      (Best | Base | Worst) for each of the 3 forecast months.
    - data/scenario.csv: account_code, month, scenario, amount
      (scenario is one of "base", "best", "worst")

Run with:
    python scenario.py
"""

import pandas as pd

WEIGHTS = [1, 2, 3]
FORECAST_MONTHS = 3
FLEX_TYPES = {'Revenue', 'COGS', 'OpEx'}  # account_types that get a best/worst swing

coa = pd.read_csv('data/chart_of_accounts.csv')
actuals = pd.read_csv('data/actuals.csv')

if 'flow' not in coa.columns:
    raise SystemExit(
        "ERROR: chart_of_accounts.csv is missing the 'flow' column.\n"
        "Add a 'flow' column with 'income' or 'cost' for every account, "
        "then run this script again."
    )


def next_month(month_str):
    return str(pd.Period(month_str, freq='M') + 1)


def weighted_moving_average(values):
    return sum(v * w for v, w in zip(values, WEIGHTS)) / sum(WEIGHTS)


coa_idx = coa.set_index('account_code')
accounts = sorted(actuals['account_code'].unique())
last_month = sorted(actuals['month'].unique())[-1]

scenario_rows = []
volatility_report = []

for account_code in accounts:
    acct_actuals = actuals[actuals['account_code'] == account_code].sort_values('month')
    all_values = list(acct_actuals['amount'])
    history = all_values[-3:]  # for rolling the base forecast forward

    pct_changes = pd.Series(all_values).pct_change().dropna()
    volatility = pct_changes.std() if len(pct_changes) > 1 else 0.0
    if pd.isna(volatility):
        volatility = 0.0

    account_type = coa_idx.loc[account_code, 'account_type']
    flow = coa_idx.loc[account_code, 'flow']
    flexes = account_type in FLEX_TYPES

    volatility_report.append({
        'account_code': account_code,
        'account_name': coa_idx.loc[account_code, 'account_name'],
        'account_type': account_type,
        'volatility_pct': round(volatility * 100, 2),
        'flexes': flexes,
    })

    month_cursor = last_month
    for month_ahead in range(1, FORECAST_MONTHS + 1):
        base_value = round(weighted_moving_average(history), 2)
        month_cursor = next_month(month_cursor)

        if flexes and volatility > 0:
            swing = volatility * (month_ahead ** 0.5)
            if flow == 'income':
                best_value = round(max(base_value * (1 + swing), 0), 2)
                worst_value = round(max(base_value * (1 - swing), 0), 2)
            else:  # cost
                best_value = round(max(base_value * (1 - swing), 0), 2)
                worst_value = round(max(base_value * (1 + swing), 0), 2)
        else:
            best_value = worst_value = base_value

        for scenario_name, value in [('base', base_value), ('best', best_value), ('worst', worst_value)]:
            scenario_rows.append({
                'account_code': account_code, 'month': month_cursor,
                'scenario': scenario_name, 'amount': value,
            })

        history = history[1:] + [base_value]  # roll the window forward on the base case

scenario_df = pd.DataFrame(scenario_rows)
scenario_df.to_csv('data/scenario.csv', index=False)

forecast_months = sorted(scenario_df['month'].unique())

# ---------- console: volatility summary ----------
vol_df = pd.DataFrame(volatility_report)
print(f"\n{'=' * 70}")
print("  ACCOUNT VOLATILITY (std dev of month-to-month % change, 2024 actuals)")
print(f"{'=' * 70}")
print(f"{'Account':<28}{'Type':<10}{'Volatility':>12}{'Flexes?':>10}")
print('-' * 70)
for _, r in vol_df.iterrows():
    print(f"{r['account_name']:<28}{r['account_type']:<10}{r['volatility_pct']:>11.2f}%{'Yes' if r['flexes'] else 'No':>10}")

# ---------- console: P&L rollup per scenario per month ----------
scenario_with_pl = scenario_df.merge(coa[['account_code', 'pl_line', 'flow']], on='account_code')


def pl_summary(df):
    pl = df.groupby('pl_line')['amount'].sum()
    revenue = pl.get('Revenue', 0)
    cogs = pl.get('COGS', 0)
    opex = pl.get('OpEx', 0)

    non_op_df = df[df['pl_line'] == 'Non-op']
    non_op_cost = non_op_df.loc[non_op_df['flow'] == 'cost', 'amount'].sum()
    non_op_income = non_op_df.loc[non_op_df['flow'] == 'income', 'amount'].sum()
    non_op = non_op_cost - non_op_income

    gross_profit = revenue - cogs
    ebit = gross_profit - opex
    net_income = ebit - non_op
    return {'revenue': revenue, 'cogs': cogs, 'gross_profit': gross_profit,
            'opex': opex, 'ebit': ebit, 'non_op': non_op, 'net_income': net_income}


print(f"\n{'=' * 70}")
print("  P&L LINE ROLLUP — BEST / BASE / WORST")
print(f"{'=' * 70}")
for month in forecast_months:
    month_data = scenario_with_pl[scenario_with_pl['month'] == month]
    print(f"\n  --- {month} ---")
    print(f"  {'':<16}{'Best':>14}{'Base':>14}{'Worst':>14}")
    for line in ['Revenue', 'COGS', 'Gross Profit', 'OpEx', 'EBIT', 'Non-op', 'Net Income']:
        row_vals = {}
        for scenario_name in ['best', 'base', 'worst']:
            s = pl_summary(month_data[month_data['scenario'] == scenario_name])
            row_vals[scenario_name] = {
                'Revenue': s['revenue'], 'COGS': s['cogs'], 'Gross Profit': s['gross_profit'],
                'OpEx': s['opex'], 'EBIT': s['ebit'], 'Non-op': s['non_op'], 'Net Income': s['net_income'],
            }[line]
        print(f"  {line:<16}{row_vals['best']:>14,.0f}{row_vals['base']:>14,.0f}{row_vals['worst']:>14,.0f}")

print(f"\nSaved data/scenario.csv with {len(scenario_df)} rows.")
print("Done.")
