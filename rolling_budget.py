"""
rolling_budget.py

A 12-month rolling budget.

A static annual budget is set once before the year starts and then goes
stale: by Q4 you are measuring performance against assumptions made
fourteen months earlier. A rolling budget instead keeps a fixed forward
horizon. At each month-end close the elapsed month drops off the front, a
new month is added at the far end, and the whole horizon is re-budgeted
against the latest actuals. The planning window never shrinks and never
goes stale.

Method
------
Each account is budgeted independently in three steps.

1.  Seasonality. A 2x12 centred moving average is fitted to the account's
    history, and each observation is divided by it to give a ratio. The
    ratios are averaged by calendar month and normalised to mean 1.0,
    producing twelve seasonal indices. With six years of history there are
    roughly five observations behind each index.

2.  Trend. The history is deseasonalised (actual / seasonal index) and an
    ordinary least squares line is fitted over a trailing window, by
    default 36 months. Older history still informs seasonality but does not
    drag the trend.

3.  Projection. The trend line is extended across the horizon and the
    seasonal index for each target month is re-applied.

Budget, not forecast
--------------------
A forecast is a best estimate; a budget is a target. The --growth flag
replaces the fitted trend for an account type with a management growth
assumption, compounded annually from the current deseasonalised level:

    python rolling_budget.py --growth Revenue=0.08 --growth OpEx=0.03

Versioning
----------
Every roll is written to data/rolling_budget.csv stamped with the close
month it was generated from, so past versions are never overwritten. That
makes budget drift measurable: what you budgeted for September back in
March, against what you budgeted for September in August. Persistent
upward drift in cost lines, or downward drift in revenue, is how
sandbagging shows up in the numbers.

Usage
-----
    python rolling_budget.py                      roll from the last actual month
    python rolling_budget.py --as-of 2024-06
    python rolling_budget.py --horizon 18 --trend-window 24
    python rolling_budget.py --growth Revenue=0.08 --growth OpEx=0.03
    python rolling_budget.py --backfill 6         build six monthly versions
    python rolling_budget.py --variance           actuals vs budget in force
    python rolling_budget.py --drift              compare stored versions
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import fpa_core as fc

DEFAULT_HORIZON      = 12
DEFAULT_TREND_WINDOW = 36
MIN_MONTHS_FOR_SEASONALITY = 24
MIN_MONTHS_FOR_TREND       = 6

# A centred 2x12 moving average: half weight on the two end points so the
# window is symmetric about the month being smoothed.
_CMA_WEIGHTS = np.array([0.5] + [1.0] * 11 + [0.5]) / 12.0


# ---------------------------------------------------------------------------
# Seasonality
# ---------------------------------------------------------------------------

def seasonal_indices(series: pd.Series) -> dict[int, float]:
    """
    Twelve multiplicative seasonal indices from a month-indexed series.

    `series` is indexed by 'YYYY-MM' strings in ascending order. Returns
    {calendar_month: index}, normalised so the twelve average to 1.0. Falls
    back to flat 1.0 when there is too little history, or when the level is
    too close to zero for ratios to be meaningful.
    """
    flat = {m: 1.0 for m in range(1, 13)}

    if len(series) < MIN_MONTHS_FOR_SEASONALITY:
        return flat

    values = series.to_numpy(dtype=float)
    if np.nanmean(np.abs(values)) < 1e-9:
        return flat

    cma = (
        pd.Series(values)
        .rolling(window=13, center=True)
        .apply(lambda w: float(np.dot(w, _CMA_WEIGHTS)), raw=True)
    )

    # Ratio-to-moving-average, guarding against a near-zero denominator.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(np.abs(cma) > 1e-9, values / cma, np.nan)

    cal_months = [fc.calendar_month(m) for m in series.index]
    frame = pd.DataFrame({"cal_month": cal_months, "ratio": ratios}).dropna()

    if frame.empty:
        return flat

    raw = frame.groupby("cal_month")["ratio"].mean().to_dict()

    # Any calendar month with no usable ratio sits at the neutral 1.0.
    full = {m: float(raw.get(m, 1.0)) for m in range(1, 13)}

    mean_index = float(np.mean(list(full.values())))
    if mean_index <= 0:
        return flat

    return {m: v / mean_index for m, v in full.items()}


# ---------------------------------------------------------------------------
# Trend
# ---------------------------------------------------------------------------

def fit_trend(deseasonalised: pd.Series, window: int) -> tuple[float, float, float]:
    """
    OLS fit over the trailing `window` months of a deseasonalised series.

    Returns (slope_per_month, intercept, level_at_last_month) where the
    intercept is positioned so that t=0 is the first month of the window.
    """
    tail = deseasonalised.tail(window)
    y = tail.to_numpy(dtype=float)
    n = len(y)

    if n < MIN_MONTHS_FOR_TREND:
        level = float(y.mean()) if n else 0.0
        return 0.0, level, level

    x = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    level_at_last = slope * (n - 1) + intercept
    return float(slope), float(intercept), float(level_at_last)


# ---------------------------------------------------------------------------
# Budget generation
# ---------------------------------------------------------------------------

def build_rolling_budget(
    actuals: pd.DataFrame,
    coa: pd.DataFrame,
    as_of: str,
    horizon: int = DEFAULT_HORIZON,
    trend_window: int = DEFAULT_TREND_WINDOW,
    growth: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Budget the `horizon` months following `as_of`, using only actuals up to
    and including `as_of`.

    Honouring that cutoff is what makes a backfilled version history
    meaningful: a version stamped 2024-03 must not have been able to see
    April's actuals, or any drift it shows is an artefact.

    Returns (budget_rows, diagnostics) where budget_rows carries
    version_month / account_code / month / amount.
    """
    growth = growth or {}

    history = actuals[actuals["month"] <= as_of]
    if history.empty:
        raise fc.DataError(f"No actuals at or before {as_of}.")

    target_months = fc.month_range(fc.next_month(as_of), horizon)
    account_types = coa.set_index("account_code")["account_type"].to_dict()

    budget_rows: list[dict] = []
    diagnostics: list[dict] = []

    for account_code in sorted(history["account_code"].unique()):
        account_type = account_types.get(account_code, "Unknown")

        series = (
            history[history["account_code"] == account_code]
            .sort_values("month")
            .set_index("month")["amount"]
            .astype(float)
        )

        indices = seasonal_indices(series)
        deseasonalised = pd.Series(
            [v / indices[fc.calendar_month(m)] for m, v in series.items()],
            index=series.index,
        )

        slope, _, level_at_last = fit_trend(deseasonalised, trend_window)

        rate = growth.get(account_type)
        if rate is not None:
            # Management target: compound the current level rather than
            # extending the fitted slope.
            projector = lambda k, lvl=level_at_last, r=rate: lvl * ((1.0 + r) ** (k / 12.0))
            basis = f"target {rate:+.1%}/yr"
        else:
            projector = lambda k, lvl=level_at_last, s=slope: lvl + s * k
            basis = "fitted trend"

        for k, month in enumerate(target_months, start=1):
            level = projector(k)
            amount = level * indices[fc.calendar_month(month)]
            budget_rows.append(
                {
                    "version_month": as_of,
                    "account_code": account_code,
                    "month": month,
                    "amount": round(max(amount, 0.0), 2),
                }
            )

        seasonal_spread = max(indices.values()) - min(indices.values())
        diagnostics.append(
            {
                "account_code": account_code,
                "account_type": account_type,
                "months_history": len(series),
                "level": round(level_at_last, 2),
                "slope_per_month": round(slope, 2),
                "basis": basis,
                "seasonal_spread": round(seasonal_spread, 3),
                "peak_month": max(indices, key=indices.get),
                "trough_month": min(indices, key=indices.get),
            }
        )

    return pd.DataFrame(budget_rows), pd.DataFrame(diagnostics)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_version(new_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Append a version to data/rolling_budget.csv, replacing that version if
    it already exists, and refresh the current-version convenience file.
    """
    if fc.ROLLING_BUDGET_PATH.exists():
        existing = pd.read_csv(fc.ROLLING_BUDGET_PATH)
        existing["version_month"] = existing["version_month"].astype(str)
        versions_added = set(new_rows["version_month"].unique())
        existing = existing[~existing["version_month"].isin(versions_added)]
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows.copy()

    combined = combined.sort_values(["version_month", "account_code", "month"])
    combined.to_csv(fc.ROLLING_BUDGET_PATH, index=False)

    # Latest version, written in the same shape as budget.csv so it drops
    # straight into variance_analysis.py and the dashboard.
    latest = combined["version_month"].max()
    current = combined[combined["version_month"] == latest][
        ["account_code", "month", "amount"]
    ]
    current.to_csv(fc.ROLLING_CURRENT_PATH, index=False)

    return combined


# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------

def drift_report(all_versions: pd.DataFrame, coa: pd.DataFrame) -> pd.DataFrame:
    """
    For every target month budgeted in two or more versions, compare the
    earliest and latest view of it, rolled up to P&L line.
    """
    versions = sorted(all_versions["version_month"].unique())
    if len(versions) < 2:
        return pd.DataFrame()

    joined = fc.attach_coa(all_versions, coa)
    grouped = (
        joined.groupby(["version_month", "month", "pl_line"])["amount"]
        .sum()
        .reset_index()
    )

    rows = []
    for (month, pl_line), block in grouped.groupby(["month", "pl_line"]):
        block = block.sort_values("version_month")
        if len(block) < 2:
            continue
        first, last = block.iloc[0], block.iloc[-1]
        change = last["amount"] - first["amount"]
        rows.append(
            {
                "target_month": month,
                "pl_line": pl_line,
                "first_version": first["version_month"],
                "first_budget": first["amount"],
                "latest_version": last["version_month"],
                "latest_budget": last["amount"],
                "drift": change,
                "drift_pct": (change / first["amount"] * 100) if first["amount"] else 0.0,
                "revisions": len(block),
            }
        )

    return pd.DataFrame(rows).sort_values(["target_month", "pl_line"])


# ---------------------------------------------------------------------------
# Budget in force
#
# Variance reporting against a rolling budget has to answer "which version?".
# The honest comparison is the budget that was actually in force when the
# month was traded — the most recent version published strictly before it.
# Comparing actuals against a budget rolled after the fact would be marking
# your own homework.
# ---------------------------------------------------------------------------

def budget_in_force(all_versions: pd.DataFrame) -> pd.DataFrame:
    """
    For each account and target month, the amount from the newest version
    published strictly before that month began.
    """
    df = all_versions.copy()
    df["version_month"] = df["version_month"].astype(str)
    df = df[df["version_month"] < df["month"]]
    if df.empty:
        return pd.DataFrame(columns=["account_code", "month", "amount", "version_month"])

    df = df.sort_values(["account_code", "month", "version_month"])
    latest = df.groupby(["account_code", "month"], as_index=False).last()
    return latest[["account_code", "month", "amount", "version_month"]]


def print_variance_report(all_versions: pd.DataFrame, actuals: pd.DataFrame,
                          coa: pd.DataFrame) -> None:
    """Actuals vs the budget that was in force, for every overlapping month."""
    in_force = budget_in_force(all_versions)
    if in_force.empty:
        print("\nNo budget version predates any actual month — nothing to compare.")
        return

    merged = actuals.merge(
        in_force, on=["account_code", "month"], suffixes=("_actual", "_budget")
    )
    if merged.empty:
        print("\nThe budget horizon does not overlap any actual month yet.")
        return

    joined = fc.attach_coa(
        merged.rename(columns={"amount_actual": "amount"}), coa
    )
    joined["amount_budget"] = merged["amount_budget"].values

    months = sorted(joined["month"].unique())

    print()
    print("=" * 78)
    print("  ACTUALS vs BUDGET IN FORCE")
    print("  Each month measured against the newest version published before it")
    print("=" * 78)
    print(f"{'Month':<10}{'Set at':<10}{'Line':<14}{'Budget':>12}{'Actual':>12}"
          f"{'Var':>11}{'Var %':>9}")
    print("-" * 78)

    for month in months:
        block = joined[joined["month"] == month]
        set_at = block["version_month"].iloc[0]
        b = fc.pl_rollup(block, amount_col="amount_budget")
        a = fc.pl_rollup(block, amount_col="amount")
        for label, key in (("Revenue", "revenue"), ("COGS", "cogs"),
                           ("OpEx", "opex"), ("Net Income", "net_income")):
            var = a[key] - b[key]
            pct = (var / b[key] * 100) if b[key] else 0.0
            print(f"{month:<10}{set_at:<10}{label:<14}"
                  f"{b[key]:>12,.0f}{a[key]:>12,.0f}{var:>11,.0f}{pct:>8.1f}%")
        print("-" * 78)

    # Horizon-level accuracy of the budget as a predictor.
    errs = []
    for month in months:
        block = joined[joined["month"] == month]
        b = fc.pl_rollup(block, amount_col="amount_budget")["revenue"]
        a = fc.pl_rollup(block, amount_col="amount")["revenue"]
        if a:
            errs.append(abs((b - a) / a) * 100)
    if errs:
        print(f"  Revenue MAPE across {len(errs)} month(s): {np.mean(errs):.2f}%")


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def print_budget_report(budget: pd.DataFrame, coa: pd.DataFrame,
                        diagnostics: pd.DataFrame, as_of: str) -> None:
    months = sorted(budget["month"].unique())
    joined = fc.attach_coa(budget, coa)

    print()
    print("=" * 78)
    print(f"  ROLLING BUDGET  |  rolled at close of {as_of}")
    print(f"  Horizon: {months[0]} to {months[-1]}  ({len(months)} months)")
    print("=" * 78)

    pl = fc.pl_by_month(joined, months)

    print()
    print(f"{'P&L line':<16}" + "".join(f"{m[-7:]:>12}" for m in months[:6]) + f"{'FY total':>14}")
    print("-" * 78)

    line_map = [
        ("Revenue",      "revenue"),
        ("COGS",         "cogs"),
        ("Gross Profit", "gross_profit"),
        ("OpEx",         "opex"),
        ("EBIT",         "ebit"),
        ("Net Income",   "net_income"),
    ]
    for label, key in line_map:
        shown = "".join(f"{pl.iloc[i][key]:>12,.0f}" for i in range(min(6, len(pl))))
        print(f"{label:<16}{shown}{pl[key].sum():>14,.0f}")

    print()
    print(f"  Horizon gross margin : {pl['gross_profit'].sum() / pl['revenue'].sum() * 100:.1f}%")
    print(f"  Horizon net margin   : {pl['net_income'].sum() / pl['revenue'].sum() * 100:.1f}%")

    seasonal = diagnostics[diagnostics["seasonal_spread"] > 0.05].sort_values(
        "seasonal_spread", ascending=False
    )
    if not seasonal.empty:
        print()
        print("  Strongest seasonality detected")
        print("  " + "-" * 64)
        names = coa.set_index("account_code")["account_name"].to_dict()
        for _, r in seasonal.head(5).iterrows():
            print(
                f"  {names.get(r['account_code'], r['account_code']):<28}"
                f"spread {r['seasonal_spread']:.2f}   "
                f"peak M{int(r['peak_month']):<3} trough M{int(r['trough_month'])}"
            )


def print_drift_report(drift: pd.DataFrame) -> None:
    if drift.empty:
        print(
            "\nOnly one budget version stored — nothing to compare yet.\n"
            "Run with --backfill 6 to build a version history from past closes."
        )
        return

    print()
    print("=" * 78)
    print("  BUDGET DRIFT  |  earliest view of a month vs the latest view")
    print("=" * 78)
    print(
        f"{'Month':<10}{'Line':<14}{'First':>12}{'Latest':>12}"
        f"{'Drift':>12}{'Drift %':>10}{'Revs':>6}"
    )
    print("-" * 78)

    for _, r in drift[drift["pl_line"].isin(["Revenue", "COGS", "OpEx"])].iterrows():
        print(
            f"{r['target_month']:<10}{r['pl_line']:<14}"
            f"{r['first_budget']:>12,.0f}{r['latest_budget']:>12,.0f}"
            f"{r['drift']:>12,.0f}{r['drift_pct']:>9.1f}%{r['revisions']:>6}"
        )

    print()
    print("  Direction of travel by line")
    print("  " + "-" * 64)
    for pl_line, block in drift.groupby("pl_line"):
        mean_drift = block["drift_pct"].mean()
        if pl_line in ("Revenue",):
            reading = "targets being cut" if mean_drift < -1 else (
                "targets being raised" if mean_drift > 1 else "stable")
        else:
            reading = "cost estimates creeping up" if mean_drift > 1 else (
                "cost estimates coming down" if mean_drift < -1 else "stable")
        print(f"  {pl_line:<14}{mean_drift:>8.1f}%   {reading}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_growth(pairs: list[str] | None) -> dict[str, float]:
    growth: dict[str, float] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--growth expects TYPE=RATE, got '{pair}'")
        account_type, raw = pair.split("=", 1)
        try:
            growth[account_type.strip()] = float(raw)
        except ValueError:
            raise SystemExit(f"--growth rate must be a number, got '{raw}'")
    return growth


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a rolling budget with seasonality and trend."
    )
    parser.add_argument("--as-of", dest="as_of", default=None,
                        help="Close month to roll from (YYYY-MM). Default: last actual month.")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON,
                        help=f"Months to budget forward (default {DEFAULT_HORIZON}).")
    parser.add_argument("--trend-window", type=int, default=DEFAULT_TREND_WINDOW,
                        help=f"Months of history for the trend fit (default {DEFAULT_TREND_WINDOW}).")
    parser.add_argument("--growth", action="append", metavar="TYPE=RATE",
                        help="Override the fitted trend with an annual growth target, "
                             "e.g. --growth Revenue=0.08")
    parser.add_argument("--backfill", type=int, default=0, metavar="N",
                        help="Also generate the N monthly versions preceding --as-of.")
    parser.add_argument("--variance", action="store_true",
                        help="Compare actuals against the budget in force for each month.")
    parser.add_argument("--drift", action="store_true",
                        help="Print the drift report across stored versions.")
    parser.add_argument("--quiet", action="store_true", help="Suppress the budget report.")
    args = parser.parse_args(argv)

    try:
        coa = fc.load_coa()
        actuals = fc.load_actuals()
    except fc.DataError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    all_months = sorted(actuals["month"].unique())
    as_of = args.as_of or all_months[-1]

    if as_of not in all_months:
        print(f"ERROR: no actuals for {as_of}. Available: {all_months[0]} to {all_months[-1]}",
              file=sys.stderr)
        return 1

    growth = parse_growth(args.growth)

    # Oldest first, so the newest ends up as the current version.
    close_months = [
        fc.add_months(as_of, -offset) for offset in range(args.backfill, -1, -1)
    ]
    close_months = [m for m in close_months if m in all_months]

    last_budget = last_diagnostics = None
    for close_month in close_months:
        budget, diagnostics = build_rolling_budget(
            actuals, coa, close_month,
            horizon=args.horizon,
            trend_window=args.trend_window,
            growth=growth,
        )
        combined = save_version(budget)
        last_budget, last_diagnostics = budget, diagnostics

    if not args.quiet and last_budget is not None:
        print_budget_report(last_budget, coa, last_diagnostics, close_months[-1])

    if len(close_months) > 1:
        print(f"\n  Stored {len(close_months)} versions: {close_months[0]} to {close_months[-1]}")

    print(f"\nWrote {fc.ROLLING_BUDGET_PATH.name} (all versions) "
          f"and {fc.ROLLING_CURRENT_PATH.name} (latest, budget.csv schema).")

    if args.variance:
        print_variance_report(combined, actuals, coa)

    if args.drift:
        print_drift_report(drift_report(combined, coa))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
