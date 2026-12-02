"""
generate_historical_actuals.py

Backfills 5 years of history (2019-2023) before the existing 2024 actuals,
so the project has 6 years of monthly data (72 months) to show progress
over time instead of a single year.

2024 is treated as the anchor / "current" year and is NOT touched - every
row already in data/actuals.csv stays byte-identical. This matters because
forecast.csv, scenario.csv, and backtest.csv all assume Dec-2024 is the
most recent actual month.

How each earlier year is built, per account:
    1. Take the account's 12 actual 2024 values and compute its average
       and its "shape" - each month's value as a ratio to that average
       (e.g. Product sales' Dec/avg ratio > 1 because Dec is the seasonal
       peak). This shape is assumed to repeat every year - a real business's
       seasonal pattern (e.g. a strong Q4) typically does recur annually.
    2. Apply a per-account year-over-year growth rate (GROWTH_RATES below)
       to shrink the account's average value backwards, one year at a time,
       from the 2024 level down to 2019.
    3. Multiply that shrunk average by the same shape ratios from step 1,
       so every historical year has the same within-year seasonal pattern
       as 2024, just at a smaller overall scale.
    4. Add a little reproducible month-to-month noise (seed 42) - except
       for accounts that are perfectly flat in 2024 (Rent, Software
       subscriptions, Depreciation, Interest expense - all fixed/contractual
       per the chart of accounts notes), which stay flat within each
       historical year too, just at that year's level.

Growth story (steady, consistent YoY growth - no dip years):
    - Revenue grows fastest (15-20%/yr, Subscription revenue fastest of all
      as the "recurring revenue" growth engine).
    - COGS grows slower than Revenue (14%/yr) and OpEx slower still
      (7-12%/yr) - so gross margin AND operating margin both improve over
      the 6 years as the company matures. This is the main "progress over
      time" story the historical data is meant to support.
    - Non-op: Interest expense grows slowly (modest early debt), Interest
      income grows faster (more cash on hand as the company gets
      profitable), Tax expense grows fastest of all (it scales with a
      profit base that's compounding faster than revenue).

A side effect worth knowing about: once actuals.csv spans multiple years,
scenario.py's volatility calc (S1) and backtest.py's MAPE calc (S2) will
see a real recurring Dec -> Jan seasonal drop at every year boundary that
a single year of data couldn't reveal. That's not a bug in this script -
it's the same seasonality baked into 2024 alone, now visible statistically
because there's enough history to repeat it. Expect S1/S2 numbers to shift
after running this and documenting them again.

Run ONCE to (re)create data/actuals.csv with full 2019-2024 history:
    python generate_historical_actuals.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)  # reproducible numbers every time you run this

HISTORICAL_YEARS = [2019, 2020, 2021, 2022, 2023]  # 2024 already exists, untouched
NOISE_SCALE = 0.015  # small month-to-month noise on top of the smooth trend+seasonality

# Per-account year-over-year growth rate, applied backwards from 2024.
# Revenue > COGS > OpEx growth is the deliberate "margin improves over time" story.
GROWTH_RATES = {
    4001: 0.18,  # Product sales
    4002: 0.18,  # Service revenue
    4003: 0.20,  # Subscription revenue - fastest-growing recurring revenue line
    4090: 0.18,  # Other income
    5001: 0.14,  # Raw materials
    5002: 0.14,  # Direct labour
    5003: 0.14,  # Manufacturing overhead
    5004: 0.14,  # Freight and delivery
    6001: 0.12,  # Salaries and wages - headcount scales with growth
    6002: 0.07,  # Rent and facilities - step increases (new leases), not continuous
    6003: 0.12,  # Marketing and advertising - scales with growth
    6004: 0.10,  # Software subscriptions
    6005: 0.10,  # Travel and entertainment
    6006: 0.10,  # Professional services
    6007: 0.08,  # Depreciation - tracks a slower-growing asset base
    6090: 0.10,  # Other operating expenses
    7001: 0.05,  # Interest expense - modest, early debt mostly unchanged
    7002: 0.15,  # Interest income - grows with accumulating cash reserves
    7003: 0.20,  # Tax expense - tracks profit, which compounds faster than revenue
}

actuals_2024 = pd.read_csv('data/actuals.csv')
missing = set(actuals_2024['account_code'].unique()) - set(GROWTH_RATES.keys())
if missing:
    raise SystemExit(
        f"ERROR: no GROWTH_RATES entry for account_code(s) {sorted(missing)}. "
        "Add a growth rate for every account before running this script."
    )

historical_rows = []

for account_code, group in actuals_2024.groupby('account_code'):
    group = group.sort_values('month')
    values_2024 = group['amount'].to_numpy(dtype=float)
    avg_2024 = values_2024.mean()
    shape_ratio = values_2024 / avg_2024  # 12 ratios, one per calendar month
    is_flat = np.isclose(values_2024.std(), 0)  # e.g. Rent, Software subs, Depreciation, Interest expense
    growth_rate = GROWTH_RATES[account_code]

    for year in HISTORICAL_YEARS:
        years_back = 2024 - year  # 2023 -> 1, ..., 2019 -> 5
        year_avg = avg_2024 / ((1 + growth_rate) ** years_back)

        for month_idx in range(12):
            raw_value = year_avg * shape_ratio[month_idx]
            if not is_flat:
                raw_value *= np.random.normal(loc=1.0, scale=NOISE_SCALE)
            value = max(round(raw_value / 10) * 10, 10)  # round to nearest $10, floor at $10

            historical_rows.append({
                'account_code': account_code,
                'month': f"{year}-{month_idx + 1:02d}",
                'amount': value,
            })

historical_df = pd.DataFrame(historical_rows)

# Keep the original 2024 rows completely untouched - append them after the
# new historical rows, then sort chronologically (month, then account_code,
# which matches the existing file's per-month account ordering already).
full_df = pd.concat([historical_df, actuals_2024], ignore_index=True)
full_df = full_df.sort_values(['month', 'account_code']).reset_index(drop=True)

full_df.to_csv('data/actuals.csv', index=False)

print(f"Backfilled {HISTORICAL_YEARS[0]}-{HISTORICAL_YEARS[-1]} "
      f"({len(historical_df)} rows) before existing 2024 actuals.")
print(f"data/actuals.csv now has {len(full_df)} rows, "
      f"{full_df['month'].nunique()} months, {full_df['account_code'].nunique()} accounts.")

# ---------- sanity print: one revenue account's full trajectory ----------
sample = full_df[full_df['account_code'] == 4001].sort_values('month')
annual = sample.assign(year=sample['month'].str[:4]).groupby('year')['amount'].sum()
print("\nProduct sales (4001) - annual total by year:")
for yr, total in annual.items():
    print(f"  {yr}: {total:>12,.0f}")
