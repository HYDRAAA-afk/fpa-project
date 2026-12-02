"""
fpa_core.py

Shared data access, validation and P&L logic for the FP&A tool.

Every module loads data through this file rather than calling pd.read_csv
directly. That keeps a single seam between the tool and its data source, so
swapping flat files for a live source (TallyPrime, an ERP, a database) is a
change to this file alone and nothing downstream has to know.

It also holds the P&L rollup, which was previously duplicated in main.py,
forecast.py and dashboard.py — three copies of the same Non-op netting rule
is three places for it to drift out of sync.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
#
# Anchored to this file rather than the working directory, so every module
# runs correctly regardless of where it was launched from (python main.py,
# streamlit run, a scheduled task, a test runner).
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

COA_PATH             = DATA_DIR / "chart_of_accounts.csv"
ACTUALS_PATH         = DATA_DIR / "actuals.csv"
BUDGET_PATH          = DATA_DIR / "budget.csv"
FORECAST_PATH        = DATA_DIR / "forecast.csv"
ROLLING_BUDGET_PATH  = DATA_DIR / "rolling_budget.csv"
ROLLING_CURRENT_PATH = DATA_DIR / "rolling_budget_current.csv"

REQUIRED_COA_COLUMNS    = {"account_code", "account_name", "account_type", "pl_line", "flow"}
REQUIRED_LEDGER_COLUMNS = {"account_code", "month", "amount"}
VALID_FLOWS             = {"income", "cost"}


class DataError(Exception):
    """Input data is missing, malformed, or internally inconsistent."""


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------

def load_coa(path: Path | str = COA_PATH) -> pd.DataFrame:
    """Load the chart of accounts and fail loudly if it is not usable."""
    path = Path(path)
    if not path.exists():
        raise DataError(f"Chart of accounts not found: {path}")

    coa = pd.read_csv(path)

    missing = REQUIRED_COA_COLUMNS - set(coa.columns)
    if missing:
        raise DataError(
            f"{path.name} is missing required column(s): {sorted(missing)}. "
            f"Every account needs account_code, account_name, account_type, "
            f"pl_line and flow."
        )

    bad_flows = set(coa["flow"].dropna().unique()) - VALID_FLOWS
    if bad_flows:
        raise DataError(
            f"{path.name} has invalid 'flow' values: {sorted(bad_flows)}. "
            f"Use only 'income' or 'cost'."
        )

    if coa["flow"].isna().any():
        blank = coa.loc[coa["flow"].isna(), "account_code"].tolist()
        raise DataError(f"{path.name} has a blank 'flow' for account(s): {blank}")

    duplicated = coa.loc[coa["account_code"].duplicated(), "account_code"].tolist()
    if duplicated:
        raise DataError(f"{path.name} has duplicate account_code(s): {duplicated}")

    return coa


def load_ledger(path: Path | str, label: str = "ledger") -> pd.DataFrame:
    """
    Load any file in the actuals/budget/forecast shape:
    account_code, month, amount.
    """
    path = Path(path)
    if not path.exists():
        raise DataError(f"{label.capitalize()} file not found: {path}")

    df = pd.read_csv(path)

    missing = REQUIRED_LEDGER_COLUMNS - set(df.columns)
    if missing:
        raise DataError(f"{path.name} is missing required column(s): {sorted(missing)}")

    df["month"] = df["month"].astype(str).str.strip()
    bad_months = df.loc[~df["month"].str.match(r"^\d{4}-\d{2}$"), "month"].unique()
    if len(bad_months):
        raise DataError(
            f"{path.name} has month values that are not YYYY-MM: {list(bad_months)[:5]}"
        )

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    if df["amount"].isna().any():
        n = int(df["amount"].isna().sum())
        raise DataError(f"{path.name} has {n} row(s) with a non-numeric amount.")

    return df


def load_actuals(path: Path | str = ACTUALS_PATH) -> pd.DataFrame:
    return load_ledger(path, "actuals")


def load_budget(path: Path | str = BUDGET_PATH) -> pd.DataFrame:
    return load_ledger(path, "budget")


def attach_coa(ledger: pd.DataFrame, coa: pd.DataFrame) -> pd.DataFrame:
    """
    Join a ledger-shaped frame to the chart of accounts, and fail if any
    account code in the ledger is not in the chart. A silent left-join here
    would quietly drop those amounts out of the P&L.
    """
    merged = ledger.merge(
        coa[["account_code", "account_name", "account_type", "pl_line", "flow"]],
        on="account_code",
        how="left",
    )

    orphans = sorted(merged.loc[merged["pl_line"].isna(), "account_code"].unique())
    if orphans:
        raise DataError(
            f"These account codes appear in the data but not in the chart of "
            f"accounts: {orphans}. Add them to chart_of_accounts.csv, or their "
            f"amounts will be silently excluded from the P&L."
        )

    return merged


def load_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience loader: returns (coa, actuals, actuals joined to coa)."""
    coa = load_coa()
    actuals = load_actuals()
    return coa, actuals, attach_coa(actuals, coa)


# ---------------------------------------------------------------------------
# Month arithmetic
# ---------------------------------------------------------------------------

def next_month(month: str) -> str:
    """'2024-12' -> '2025-01'"""
    return str(pd.Period(month, freq="M") + 1)


def add_months(month: str, n: int) -> str:
    return str(pd.Period(month, freq="M") + n)


def month_range(start: str, periods: int) -> list[str]:
    """`periods` consecutive months beginning at `start`, inclusive."""
    base = pd.Period(start, freq="M")
    return [str(base + i) for i in range(periods)]


def months_between(start: str, end: str) -> int:
    return (pd.Period(end, freq="M") - pd.Period(start, freq="M")).n


def calendar_month(month: str) -> int:
    """'2024-07' -> 7"""
    return pd.Period(month, freq="M").month


# ---------------------------------------------------------------------------
# P&L rollup
#
# Non-op mixes income accounts (interest income) with cost accounts (interest
# expense, tax). Summing the line raw would treat income as a cost, so it is
# netted by flow: non_op = costs - income, then subtracted from EBIT.
# ---------------------------------------------------------------------------

def pl_rollup(df: pd.DataFrame, amount_col: str = "amount") -> dict:
    """
    Roll a coa-joined frame up into P&L lines.

    Expects pl_line and flow columns (use attach_coa first). Returns a dict
    of the standard P&L lines; every consumer formats it however it likes.
    """
    for col in ("pl_line", "flow"):
        if col not in df.columns:
            raise DataError(
                f"pl_rollup needs a '{col}' column — join to the chart of "
                f"accounts with attach_coa() first."
            )

    by_line = df.groupby("pl_line")[amount_col].sum()

    revenue = float(by_line.get("Revenue", 0.0))
    cogs    = float(by_line.get("COGS", 0.0))
    opex    = float(by_line.get("OpEx", 0.0))

    non_op_rows   = df[df["pl_line"] == "Non-op"]
    non_op_cost   = float(non_op_rows.loc[non_op_rows["flow"] == "cost", amount_col].sum())
    non_op_income = float(non_op_rows.loc[non_op_rows["flow"] == "income", amount_col].sum())
    non_op        = non_op_cost - non_op_income

    gross_profit = revenue - cogs
    gross_margin = (gross_profit / revenue * 100) if revenue else 0.0
    ebit         = gross_profit - opex
    net_income   = ebit - non_op

    return {
        "revenue":       revenue,
        "cogs":          cogs,
        "gross_profit":  gross_profit,
        "gross_margin":  gross_margin,
        "opex":          opex,
        "ebit":          ebit,
        "non_op":        non_op,
        "non_op_cost":   non_op_cost,
        "non_op_income": non_op_income,
        "net_income":    net_income,
    }


def format_pl(rollup: dict, title: str, width: int = 44) -> str:
    """Render a pl_rollup() dict as the console P&L block."""
    rule = "-" * (width - 8)
    lines = [
        "=" * width,
        f"  P&L Statement - {title}",
        "=" * width,
        f"  Revenue:         {rollup['revenue']:>14,.0f}",
        f"  COGS:            {rollup['cogs']:>14,.0f}",
        f"  {rule}",
        f"  Gross Profit:    {rollup['gross_profit']:>14,.0f}  ({rollup['gross_margin']:.1f}%)",
        f"  OpEx:            {rollup['opex']:>14,.0f}",
        f"  {rule}",
        f"  EBIT:            {rollup['ebit']:>14,.0f}",
        f"  Non-operating:   {rollup['non_op']:>14,.0f}",
        f"  {rule}",
        f"  Net Income:      {rollup['net_income']:>14,.0f}",
        "=" * width,
    ]
    return "\n".join(lines)


def pl_by_month(df: pd.DataFrame, months: list[str] | None = None,
                amount_col: str = "amount") -> pd.DataFrame:
    """P&L rollup for each month, one row per month."""
    months = months if months is not None else sorted(df["month"].unique())
    rows = []
    for month in months:
        roll = pl_rollup(df[df["month"] == month], amount_col=amount_col)
        roll["month"] = month
        rows.append(roll)
    cols = ["month", "revenue", "cogs", "gross_profit", "gross_margin",
            "opex", "ebit", "non_op", "net_income"]
    return pd.DataFrame(rows)[cols]
