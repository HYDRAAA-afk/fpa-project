"""
dashboard.py

O5: Interactive Streamlit dashboard - the single entry point that ties
together the P&L (O2), budget vs actuals variance (O3), and 3-month
rolling forecast (O4) into one automated report.

This file does NOT depend on running main.py / variance_analysis.py /
forecast.py first - it reads the raw data files directly and recomputes
everything itself, so "streamlit run dashboard.py" is the one command
that produces the full report.

Data required (already in data/):
    chart_of_accounts.csv  - account_code, account_name, account_type,
                              pl_line, notes, flow
    actuals.csv            - account_code, month, amount
    budget.csv              - account_code, month, amount (from generate_budget.py)

Run with:
    streamlit run dashboard.py
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import fpa_core as fc
from rolling_budget import (
    build_rolling_budget,
    budget_in_force,
    drift_report,
)

st.set_page_config(page_title="FP&A Dashboard", layout="wide")

WEIGHTS = [1, 2, 3]  # weighted moving average weights, oldest -> newest
FORECAST_MONTHS = 3
FLEX_TYPES = {'Revenue', 'COGS', 'OpEx'}  # account_types that get a best/worst swing (S1)


# ---------------------------------------------------------------- data ----

@st.cache_data
def load_data():
    coa = pd.read_csv('data/chart_of_accounts.csv')
    actuals = pd.read_csv('data/actuals.csv')
    budget = pd.read_csv('data/budget.csv')

    if 'flow' not in coa.columns or not set(coa['flow'].unique()).issubset({'income', 'cost'}):
        st.error(
            "chart_of_accounts.csv must have a 'flow' column with only "
            "'income' or 'cost' values for every account."
        )
        st.stop()

    return coa, actuals, budget


@st.cache_data
def build_forecast(actuals):
    """Same weighted-moving-average logic as forecast.py, kept inline here
    so the dashboard is fully self-contained."""
    accounts = sorted(actuals['account_code'].unique())
    last_month = sorted(actuals['month'].unique())[-1]

    rows = []
    for account_code in accounts:
        history = list(
            actuals[actuals['account_code'] == account_code].sort_values('month')['amount']
        )[-3:]
        month_cursor = last_month
        for _ in range(FORECAST_MONTHS):
            value = round(sum(v * w for v, w in zip(history, WEIGHTS)) / sum(WEIGHTS), 2)
            month_cursor = str(pd.Period(month_cursor, freq='M') + 1)
            rows.append({'account_code': account_code, 'month': month_cursor, 'amount': value})
            history = history[1:] + [value]

    return pd.DataFrame(rows)


@st.cache_data
def build_scenario(actuals, coa):
    """Best/Base/Worst scenarios (S1) - same logic as scenario.py, kept
    inline so the dashboard is fully self-contained.

    Base = the O4 weighted moving average forecast.
    Best/Worst = base adjusted by each account's own historical volatility
    (std dev of month-to-month % change), applied in the favorable
    direction for best and unfavorable for worst (using the flow column),
    widening with sqrt(months ahead). Only Revenue/COGS/OpEx accounts
    flex - Non-op (Interest, Tax, Depreciation) uses the base value in
    every scenario since it's mostly fixed/contractual.
    """
    coa_idx = coa.set_index('account_code')
    accounts = sorted(actuals['account_code'].unique())
    last_month = sorted(actuals['month'].unique())[-1]

    rows = []
    volatility_rows = []
    for account_code in accounts:
        all_values = list(
            actuals[actuals['account_code'] == account_code].sort_values('month')['amount']
        )
        history = all_values[-3:]

        pct_changes = pd.Series(all_values).pct_change().dropna()
        volatility = pct_changes.std() if len(pct_changes) > 1 else 0.0
        if pd.isna(volatility):
            volatility = 0.0

        account_type = coa_idx.loc[account_code, 'account_type']
        flow = coa_idx.loc[account_code, 'flow']
        flexes = account_type in FLEX_TYPES

        volatility_rows.append({
            'account_code': account_code,
            'account_name': coa_idx.loc[account_code, 'account_name'],
            'account_type': account_type,
            'volatility_pct': round(volatility * 100, 2),
            'flexes': 'Yes' if flexes else 'No',
        })

        month_cursor = last_month
        for month_ahead in range(1, FORECAST_MONTHS + 1):
            base_value = round(sum(v * w for v, w in zip(history, WEIGHTS)) / sum(WEIGHTS), 2)
            month_cursor = str(pd.Period(month_cursor, freq='M') + 1)

            if flexes and volatility > 0:
                swing = volatility * (month_ahead ** 0.5)
                if flow == 'income':
                    best_value = round(max(base_value * (1 + swing), 0), 2)
                    worst_value = round(max(base_value * (1 - swing), 0), 2)
                else:
                    best_value = round(max(base_value * (1 - swing), 0), 2)
                    worst_value = round(max(base_value * (1 + swing), 0), 2)
            else:
                best_value = worst_value = base_value

            for scenario_name, value in [('base', base_value), ('best', best_value), ('worst', worst_value)]:
                rows.append({
                    'account_code': account_code, 'month': month_cursor,
                    'scenario': scenario_name, 'amount': value,
                })
            history = history[1:] + [base_value]

    return pd.DataFrame(rows), pd.DataFrame(volatility_rows)


@st.cache_data
def build_backtest(actuals, coa):
    """Forecast accuracy backtest (S2) - same one-step-ahead WMA logic as
    backtest.py, kept inline so the dashboard is fully self-contained.

    For each month from the 4th actual month onward, forecasts that month
    from the 3 real actual months immediately prior (never a rolled-forward
    forecast - real actuals are always available in the backtest window)
    and compares to the real actual. Returns account_code, month, actual,
    forecast, ape (absolute percentage error, %)."""
    accounts = sorted(actuals['account_code'].unique())
    all_months = sorted(actuals['month'].unique())
    backtest_months = all_months[3:]

    rows = []
    for account_code in accounts:
        acct_actuals = (
            actuals[actuals['account_code'] == account_code]
            .sort_values('month').set_index('month')['amount']
        )
        for target_month in backtest_months:
            idx = all_months.index(target_month)
            history = [acct_actuals[all_months[i]] for i in range(idx - 3, idx)]
            forecast_value = round(sum(v * w for v, w in zip(history, WEIGHTS)) / sum(WEIGHTS), 2)
            actual_value = acct_actuals[target_month]
            ape = abs(actual_value - forecast_value) / abs(actual_value) * 100 if actual_value else None
            rows.append({
                'account_code': account_code, 'month': target_month,
                'actual': actual_value, 'forecast': forecast_value,
                'ape': round(ape, 2) if ape is not None else None,
            })

    return pd.DataFrame(rows), backtest_months


def pl_summary(df):
    """df needs columns: pl_line, flow, amount. Returns the P&L waterfall
    for whatever slice of rows you pass in (one month, one account, etc.)."""
    pl = df.groupby('pl_line')['amount'].sum()
    revenue = pl.get('Revenue', 0)
    cogs = pl.get('COGS', 0)
    opex = pl.get('OpEx', 0)

    non_op_df = df[df['pl_line'] == 'Non-op']
    non_op_cost = non_op_df.loc[non_op_df['flow'] == 'cost', 'amount'].sum()
    non_op_income = non_op_df.loc[non_op_df['flow'] == 'income', 'amount'].sum()
    non_op = non_op_cost - non_op_income

    gross_profit = revenue - cogs
    gross_margin = round(gross_profit / revenue * 100, 1) if revenue else 0
    ebit = gross_profit - opex
    net_income = ebit - non_op

    return {
        'revenue': revenue, 'cogs': cogs, 'gross_profit': gross_profit,
        'gross_margin': gross_margin, 'opex': opex, 'ebit': ebit,
        'non_op': non_op, 'net_income': net_income,
    }


@st.cache_data
def build_rolling(as_of, horizon, trend_window, growth_items):
    """
    Rolling budget for the horizon following `as_of`, using only actuals up
    to that close. Delegates to rolling_budget.py so the dashboard and the
    CLI cannot drift apart.

    growth_items arrives as a tuple of (account_type, rate) pairs because
    st.cache_data needs hashable arguments.
    """
    coa_l = fc.load_coa()
    actuals_l = fc.load_actuals()
    growth = {k: v for k, v in growth_items if v is not None}
    budget_df, diagnostics = build_rolling_budget(
        actuals_l, coa_l, as_of,
        horizon=horizon, trend_window=trend_window, growth=growth,
    )
    return budget_df, diagnostics


@st.cache_data
def load_stored_versions():
    """Version history written by rolling_budget.py, if it has been run."""
    if not fc.ROLLING_BUDGET_PATH.exists():
        return None
    df = pd.read_csv(fc.ROLLING_BUDGET_PATH)
    df["version_month"] = df["version_month"].astype(str)
    return df


def trend_table(df_merged, months):
    return pd.DataFrame([{**pl_summary(df_merged[df_merged['month'] == m]), 'month': m} for m in months])


def annual_trend_table(df_merged, years):
    """Same idea as trend_table but rolled up to one row per calendar year -
    the multi-year 'progress over time' view."""
    return pd.DataFrame([
        {**pl_summary(df_merged[df_merged['month'].str.startswith(y)]), 'year': y} for y in years
    ])


def fmt_currency(df, cols):
    """Return a copy of df with the given columns formatted as $-strings.
    Avoids pandas.Styler, which needs jinja2 (not guaranteed to be
    installed/up to date) - plain f-string formatting has no extra deps."""
    df = df.copy()
    for c in cols:
        df[c] = df[c].map(lambda v: f"${v:,.0f}")
    return df


coa, actuals, budget = load_data()
forecast = build_forecast(actuals)
scenario, volatility = build_scenario(actuals, coa)
backtest, backtest_months = build_backtest(actuals, coa)

actuals_m = actuals.merge(coa[['account_code', 'pl_line', 'account_name', 'flow']], on='account_code')
budget_m = budget.merge(coa[['account_code', 'pl_line', 'account_name', 'flow']], on='account_code')
forecast_m = forecast.merge(coa[['account_code', 'pl_line', 'account_name', 'flow']], on='account_code')
scenario_m = scenario.merge(coa[['account_code', 'pl_line', 'account_name', 'flow']], on='account_code')

# Full budget-vs-actuals merge, same logic as variance_analysis.py
variance = actuals.merge(budget, on=['account_code', 'month'], suffixes=('_actual', '_budget'))
variance = variance.merge(coa, on='account_code')
variance['variance'] = variance['amount_actual'] - variance['amount_budget']
variance['variance_pct'] = variance['variance'] / variance['amount_budget'].abs() * 100
variance['favorable'] = variance.apply(
    lambda r: r['variance'] < 0 if r['flow'] == 'cost' else r['variance'] > 0, axis=1
)
variance['flag'] = variance['favorable'].map({True: 'Favorable', False: 'Unfavorable'})

all_months = sorted(actuals_m['month'].unique())
forecast_months = sorted(forecast_m['month'].unique())
years = sorted({m[:4] for m in all_months})


# --------------------------------------------------------------- sidebar --

st.sidebar.title("FP&A Dashboard")
page = st.sidebar.radio("View", ["P&L Statement", "Budget vs Actuals", "Rolling Budget", "Forecast", "Scenario", "Backtest"])
st.sidebar.caption(f"Actuals: {all_months[0]} to {all_months[-1]}")
st.sidebar.caption(f"Forecast: {forecast_months[0]} to {forecast_months[-1]}")


# ------------------------------------------------------------ P&L page ----

if page == "P&L Statement":
    st.title("P&L Statement")

    col_y, col_m = st.columns([1, 2])
    year = col_y.selectbox("Year", years, index=len(years) - 1, key="pl_year")
    year_months = [m for m in all_months if m.startswith(year)]
    month = col_m.selectbox("Month", year_months, index=len(year_months) - 1, key="pl_month")
    s = pl_summary(actuals_m[actuals_m['month'] == month])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Revenue", f"${s['revenue']:,.0f}")
    c2.metric("Gross Profit", f"${s['gross_profit']:,.0f}", f"{s['gross_margin']}% margin")
    c3.metric("EBIT", f"${s['ebit']:,.0f}")
    c4.metric("Net Income", f"${s['net_income']:,.0f}")

    st.subheader(f"P&L Waterfall — {month}")
    fig = go.Figure(go.Waterfall(
        x=["Revenue", "COGS", "Gross Profit", "OpEx", "EBIT", "Non-op", "Net Income"],
        measure=["absolute", "relative", "total", "relative", "total", "relative", "total"],
        y=[s['revenue'], -s['cogs'], 0, -s['opex'], 0, -s['non_op'], 0],
        connector={"line": {"color": "rgb(180,180,180)"}},
    ))
    fig.update_layout(showlegend=False, height=420)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Annual Trend — {years[0]} to {years[-1]}")
    st.caption("Revenue, Gross Profit, and Net Income by year — the headline view of progress over time.")
    annual = annual_trend_table(actuals_m, years)
    fig_annual = px.bar(
        annual.melt(id_vars='year', value_vars=['revenue', 'gross_profit', 'net_income'],
                    var_name='line', value_name='amount'),
        x='year', y='amount', color='line', barmode='group',
        labels={'amount': 'Amount ($)', 'year': 'Year', 'line': ''},
    )
    st.plotly_chart(fig_annual, use_container_width=True)

    margin_display = annual[['year', 'gross_margin']].rename(columns={'year': 'Year', 'gross_margin': 'Gross Margin %'})
    margin_display['EBIT Margin %'] = (annual['ebit'] / annual['revenue'] * 100).round(1)
    margin_display['Net Margin %'] = (annual['net_income'] / annual['revenue'] * 100).round(1)
    for c in ['Gross Margin %', 'EBIT Margin %', 'Net Margin %']:
        margin_display[c] = margin_display[c].map(lambda v: f"{v:.1f}%")
    st.dataframe(margin_display, use_container_width=True, hide_index=True)

    st.subheader("Monthly Trend (full history)")
    trend = trend_table(actuals_m, all_months)
    fig2 = px.line(
        trend, x='month', y=['revenue', 'gross_profit', 'net_income'],
        markers=True, labels={'value': 'Amount ($)', 'month': 'Month', 'variable': 'Line'},
    )
    fig2.update_layout(height=420)
    st.plotly_chart(fig2, use_container_width=True)


# ------------------------------------------------------ Variance page ----

elif page == "Budget vs Actuals":
    st.title("Budget vs Actuals")

    view_mode = st.radio("View", ["Single Month", "Full Year", "All Years"], horizontal=True, key="var_view_mode")

    if view_mode in ("Single Month", "Full Year"):
        year = st.selectbox("Year", years, index=len(years) - 1, key="var_year")

    if view_mode == "Single Month":
        year_months = [m for m in all_months if m.startswith(year)]
        month = st.selectbox("Month", year_months, index=len(year_months) - 1, key="var_month")
        period_data = variance[variance['month'] == month]
        period_label = month
    elif view_mode == "Full Year":
        period_data = variance[variance['month'].str.startswith(year)]
        period_label = f"Full Year {year}"
    else:
        period_data = variance
        period_label = f"All Years ({years[0]}–{years[-1]})"

    summary = (
        period_data.groupby('pl_line')
        .agg(budget=('amount_budget', 'sum'), actual=('amount_actual', 'sum'))
        .reset_index()
    )
    summary['variance'] = summary['actual'] - summary['budget']
    summary['variance_pct'] = (summary['variance'] / summary['budget'].abs()) * 100

    # Top unfavorable accounts: single-month rows are already one row per
    # account, but full-year needs the 12 monthly rows per account collapsed
    # into an annual total before re-checking favorable/unfavorable by flow.
    if view_mode == "Single Month":
        account_view = period_data.copy()
    else:
        account_view = (
            period_data.groupby(['account_code', 'account_name', 'flow'])
            .agg(amount_budget=('amount_budget', 'sum'), amount_actual=('amount_actual', 'sum'))
            .reset_index()
        )
        account_view['variance'] = account_view['amount_actual'] - account_view['amount_budget']
        account_view['favorable'] = account_view.apply(
            lambda r: r['variance'] < 0 if r['flow'] == 'cost' else r['variance'] > 0, axis=1
        )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader(f"Summary — {period_label}")
        display_summary = summary.rename(columns={
            'pl_line': 'P&L Line', 'budget': 'Budget', 'actual': 'Actual',
            'variance': 'Variance', 'variance_pct': 'Variance %',
        })
        display_summary = fmt_currency(display_summary, ['Budget', 'Actual', 'Variance'])
        display_summary['Variance %'] = display_summary['Variance %'].map(lambda v: f"{v:.1f}%")
        st.dataframe(display_summary, use_container_width=True, hide_index=True)

        st.subheader("Top Unfavorable Accounts")
        unfavorable = account_view[~account_view['favorable']].copy()
        if unfavorable.empty:
            st.write("No unfavorable variances in this period.")
        else:
            unfavorable = unfavorable.reindex(
                unfavorable['variance'].abs().sort_values(ascending=False).index
            )
            top = unfavorable.head(5)[['account_name', 'amount_budget', 'amount_actual', 'variance']]
            top = top.rename(columns={
                'account_name': 'Account', 'amount_budget': 'Budget',
                'amount_actual': 'Actual', 'variance': 'Variance',
            })
            top = fmt_currency(top, ['Budget', 'Actual', 'Variance'])
            st.dataframe(top, use_container_width=True, hide_index=True)

    with col2:
        st.subheader(f"Budget vs Actual — {period_label}")

        # Current-period label for the chart legend, and (if one exists) the
        # prior period to compare against - previous month for Single Month,
        # previous year for Full Year. "All Years" has no natural "prior"
        # period, so it's just Budget vs Actual with no growth comparison.
        if view_mode == "Single Month":
            current_period_str = month
            prior_period_str = str(pd.Period(month, freq='M') - 1)
            prior_valid = prior_period_str in all_months
        elif view_mode == "Full Year":
            current_period_str = year
            prior_period_str = str(int(year) - 1)
            prior_valid = prior_period_str in years
        else:
            current_period_str = "All Years"
            prior_period_str = None
            prior_valid = False

        chart_data = summary.melt(id_vars='pl_line', value_vars=['budget', 'actual'],
                                   var_name='type', value_name='amount')
        chart_data['type'] = chart_data['type'].map(
            {'budget': 'Budget', 'actual': f'Actual ({current_period_str})'}
        )

        if prior_valid:
            prior_actuals = (
                actuals_m[actuals_m['month'].str.startswith(prior_period_str)]
                .groupby('pl_line')['amount'].sum().reset_index()
            )
            prior_actuals['type'] = f'Actual ({prior_period_str})'
            chart_data = pd.concat([chart_data, prior_actuals[['pl_line', 'type', 'amount']]], ignore_index=True)

            def line_value(df, line, col='amount'):
                match = df.loc[df['pl_line'] == line, col]
                return match.iloc[0] if len(match) else 0

            revenue_now = line_value(summary, 'Revenue', 'actual')
            revenue_prior = line_value(prior_actuals, 'Revenue')
            if revenue_prior:
                growth_pct = (revenue_now - revenue_prior) / abs(revenue_prior) * 100
                arrow = "▲" if growth_pct >= 0 else "▼"
                st.caption(f"Revenue vs {prior_period_str}: {arrow} {growth_pct:+.1f}%")
        else:
            st.caption(f"No prior period to compare — {current_period_str} is the first in the data.")

        fig3 = px.bar(
            chart_data, x='pl_line', y='amount', color='type', barmode='group',
            labels={'pl_line': 'P&L Line', 'amount': 'Amount ($)', 'type': ''},
        )
        st.plotly_chart(fig3, use_container_width=True)

    st.subheader(f"Net Variance % Trend — all accounts, {years[0]}–{years[-1]}")
    trend_var = (
        variance.groupby('month')
        .apply(lambda d: (d['amount_actual'].sum() - d['amount_budget'].sum()) / d['amount_budget'].sum() * 100)
        .reset_index(name='net_variance_pct')
    )
    fig4 = px.bar(trend_var, x='month', y='net_variance_pct',
                  labels={'net_variance_pct': 'Net Variance %', 'month': 'Month'})
    st.plotly_chart(fig4, use_container_width=True)


# ------------------------------------------------------- Forecast page ----

elif page == "Forecast":
    st.title("3-Month Forecast")
    st.caption(
        f"Weighted moving average (weights {WEIGHTS}), rolling forward from "
        f"actuals through {all_months[-1]}."
    )

    metric = st.selectbox(
        "Metric to chart", ['revenue', 'gross_profit', 'ebit', 'net_income'],
        format_func=lambda m: m.replace('_', ' ').title(),
    )

    actual_trend = trend_table(actuals_m, all_months)
    forecast_trend = trend_table(forecast_m, forecast_months)

    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(
        x=actual_trend['month'], y=actual_trend[metric],
        mode='lines+markers', name='Actual',
    ))
    bridge_x = [actual_trend['month'].iloc[-1]] + list(forecast_trend['month'])
    bridge_y = [actual_trend[metric].iloc[-1]] + list(forecast_trend[metric])
    fig5.add_trace(go.Scatter(
        x=bridge_x, y=bridge_y, mode='lines+markers', name='Forecast',
        line=dict(dash='dash'),
    ))
    fig5.update_layout(
        yaxis_title="Amount ($)", xaxis_title="Month",
        title=f"{metric.replace('_', ' ').title()} — Actual vs Forecast",
    )
    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("P&L Rollup — Forecast Months")
    rollup = trend_table(forecast_m, forecast_months)
    rollup = rollup[['month', 'revenue', 'cogs', 'gross_profit', 'opex', 'ebit', 'non_op', 'net_income']]
    rollup = rollup.rename(columns={
        'month': 'Month', 'revenue': 'Revenue', 'cogs': 'COGS',
        'gross_profit': 'Gross Profit', 'opex': 'OpEx', 'ebit': 'EBIT',
        'non_op': 'Non-op', 'net_income': 'Net Income',
    })
    rollup = fmt_currency(rollup, ['Revenue', 'COGS', 'Gross Profit', 'OpEx', 'EBIT', 'Non-op', 'Net Income'])
    st.dataframe(rollup, use_container_width=True, hide_index=True)

    st.subheader("Per-Account Forecast")
    pivot = forecast_m.pivot(index='account_name', columns='month', values='amount').reset_index()
    pivot = pivot.rename(columns={'account_name': 'Account'})
    pivot = fmt_currency(pivot, forecast_months)
    st.dataframe(pivot, use_container_width=True, hide_index=True)


# ------------------------------------------------------- Scenario page ----

elif page == "Scenario":
    st.title("Scenario Planning — Best / Base / Worst")
    st.caption(
        "Base = the O4 weighted-moving-average forecast. Best/Worst flex "
        "Revenue, COGS, and OpEx accounts by their own historical month-to-"
        "month volatility (wider for noisy accounts, ~0 for steady ones "
        "like Rent), widening further out the forecast goes. Non-op "
        "accounts (Interest, Tax, Depreciation) don't flex — they're "
        "mostly fixed/contractual, not a 'good vs bad' business outcome."
    )

    scenario_months = sorted(scenario_m['month'].unique())
    metric2 = st.selectbox(
        "Metric to chart", ['revenue', 'gross_profit', 'ebit', 'net_income'],
        format_func=lambda m: m.replace('_', ' ').title(), key="scenario_metric",
    )

    actual_trend2 = trend_table(actuals_m, all_months)
    base_trend = trend_table(scenario_m[scenario_m['scenario'] == 'base'], scenario_months)
    best_trend = trend_table(scenario_m[scenario_m['scenario'] == 'best'], scenario_months)
    worst_trend = trend_table(scenario_m[scenario_m['scenario'] == 'worst'], scenario_months)

    fig6 = go.Figure()
    fig6.add_trace(go.Scatter(
        x=actual_trend2['month'], y=actual_trend2[metric2],
        mode='lines+markers', name='Actual', line=dict(color='#636EFA'),
    ))
    last_month_val = actual_trend2[metric2].iloc[-1]
    last_month_x = actual_trend2['month'].iloc[-1]

    for trend_df, name, color in [
        (best_trend, 'Best', '#2CA02C'),
        (base_trend, 'Base', '#636EFA'),
        (worst_trend, 'Worst', '#D62728'),
    ]:
        bridge_x = [last_month_x] + list(trend_df['month'])
        bridge_y = [last_month_val] + list(trend_df[metric2])
        fig6.add_trace(go.Scatter(
            x=bridge_x, y=bridge_y, mode='lines+markers', name=name,
            line=dict(dash='dash', color=color),
        ))
    fig6.update_layout(
        yaxis_title="Amount ($)", xaxis_title="Month",
        title=f"{metric2.replace('_', ' ').title()} — Actual vs Best/Base/Worst",
    )
    st.plotly_chart(fig6, use_container_width=True)

    st.subheader("P&L Rollup by Scenario")
    month_choice = st.selectbox("Month", scenario_months, key="scenario_month")
    month_slice = scenario_m[scenario_m['month'] == month_choice]

    rows = []
    for line in ['Revenue', 'COGS', 'Gross Profit', 'OpEx', 'EBIT', 'Non-op', 'Net Income']:
        row = {'P&L Line': line}
        for scenario_name in ['best', 'base', 'worst']:
            s = pl_summary(month_slice[month_slice['scenario'] == scenario_name])
            row[scenario_name.title()] = {
                'Revenue': s['revenue'], 'COGS': s['cogs'], 'Gross Profit': s['gross_profit'],
                'OpEx': s['opex'], 'EBIT': s['ebit'], 'Non-op': s['non_op'], 'Net Income': s['net_income'],
            }[line]
        rows.append(row)
    rollup2 = pd.DataFrame(rows)
    rollup2 = fmt_currency(rollup2, ['Best', 'Base', 'Worst'])
    st.dataframe(rollup2, use_container_width=True, hide_index=True)

    st.subheader("Account Volatility (basis for the best/worst swing)")
    vol_display = volatility.rename(columns={
        'account_name': 'Account', 'account_type': 'Type',
        'volatility_pct': 'Volatility %', 'flexes': 'Flexes?',
    })[['Account', 'Type', 'Volatility %', 'Flexes?']]
    vol_display['Volatility %'] = vol_display['Volatility %'].map(lambda v: f"{v:.2f}%")
    st.dataframe(vol_display, use_container_width=True, hide_index=True)


# ------------------------------------------------------- Backtest page ----

elif page == "Backtest":
    st.title("Forecast Accuracy Backtest")
    st.caption(
        f"One-step-ahead backtest: for each month from {backtest_months[0]} to "
        f"{backtest_months[-1]} ({len(backtest_months)} months), the WMA "
        f"forecast (weights {WEIGHTS}) is computed from the 3 real actual "
        "months immediately prior and compared to the real actual for that "
        "month. Mean Absolute Percentage Error (MAPE) measures how far off "
        "the forecast method runs, on average, when checked against months "
        "we already know the answer for. 'Robust MAPE' excludes months "
        "where a P&L line's actual is under 10% of its own average - MAPE "
        "blows up when the denominator is near zero (e.g. EBIT/Net Income "
        "in thin-margin early years), which can hide the real accuracy."
    )

    bt_with_pl = backtest.merge(coa[['account_code', 'pl_line', 'account_name', 'account_type', 'flow']], on='account_code')

    def bt_pl_rollup(df, value_col):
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

    pl_lines = ['Revenue', 'COGS', 'Gross Profit', 'OpEx', 'EBIT', 'Non-op', 'Net Income']
    pl_ape_rows = []
    for month in backtest_months:
        month_data = bt_with_pl[bt_with_pl['month'] == month]
        actual_pl = bt_pl_rollup(month_data, 'actual')
        forecast_pl = bt_pl_rollup(month_data, 'forecast')
        for line in pl_lines:
            a, f = actual_pl[line], forecast_pl[line]
            ape = abs(a - f) / abs(a) * 100 if a else None
            pl_ape_rows.append({'month': month, 'pl_line': line, 'actual': a, 'forecast': f, 'ape': ape})
    pl_ape_df = pd.DataFrame(pl_ape_rows)
    pl_line_mape = pl_ape_df.groupby('pl_line')['ape'].mean().round(2)

    # Robust MAPE: drop months where this line's actual is under 10% of its
    # own average absolute value over the backtest window - those near-zero
    # months turn a normal dollar miss into a huge % error (see caption).
    robust_records = []
    for line in pl_lines:
        line_df = pl_ape_df[pl_ape_df['pl_line'] == line]
        threshold = 0.10 * line_df['actual'].abs().mean()
        kept = line_df[line_df['actual'].abs() >= threshold]
        excluded = line_df[line_df['actual'].abs() < threshold]
        robust_records.append({
            'pl_line': line, 'robust_mape': round(kept['ape'].mean(), 2),
            'n_excluded': len(excluded), 'excluded_months': ', '.join(excluded['month']),
        })
    robust_mape_df = pd.DataFrame(robust_records).set_index('pl_line')

    overall_mape = backtest['ape'].mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall MAPE (all accounts)", f"{overall_mape:.2f}%")
    c2.metric("Revenue-line MAPE", f"{pl_line_mape['Revenue']:.2f}%")
    c3.metric(
        "Net Income-line MAPE (robust)",
        f"{robust_mape_df.loc['Net Income', 'robust_mape']:.2f}%",
        f"raw MAPE {pl_line_mape['Net Income']:.2f}%", delta_color="off",
    )

    st.subheader("P&L Line MAPE")
    pl_mape_display = pl_line_mape.reindex(pl_lines).reset_index()
    pl_mape_display.columns = ['P&L Line', 'MAPE']
    pl_mape_display['Robust MAPE'] = [robust_mape_df.loc[l, 'robust_mape'] for l in pl_lines]
    pl_mape_display['Excluded (near-zero months)'] = [
        f"{robust_mape_df.loc[l, 'n_excluded']}: {robust_mape_df.loc[l, 'excluded_months']}"
        if robust_mape_df.loc[l, 'n_excluded'] else "" for l in pl_lines
    ]
    pl_mape_display['MAPE'] = pl_mape_display['MAPE'].map(lambda v: f"{v:.2f}%")
    pl_mape_display['Robust MAPE'] = pl_mape_display['Robust MAPE'].map(lambda v: f"{v:.2f}%")
    st.dataframe(pl_mape_display, use_container_width=True, hide_index=True)

    st.subheader("Per-Account MAPE")
    account_mape = (
        backtest.groupby('account_code')['ape'].mean().round(2).rename('mape').reset_index()
        .merge(coa[['account_code', 'account_name', 'account_type']], on='account_code')
        .sort_values('mape', ascending=False)
    )
    fig7 = px.bar(
        account_mape, x='account_name', y='mape', color='account_type',
        labels={'account_name': 'Account', 'mape': 'MAPE (%)', 'account_type': 'Type'},
        title="MAPE by Account (higher = harder to forecast)",
    )
    fig7.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig7, use_container_width=True)

    account_mape_display = account_mape.rename(
        columns={'account_name': 'Account', 'account_type': 'Type', 'mape': 'MAPE'}
    )[['Account', 'Type', 'MAPE']]
    account_mape_display['MAPE'] = account_mape_display['MAPE'].map(lambda v: f"{v:.2f}%")
    st.dataframe(account_mape_display, use_container_width=True, hide_index=True)

    st.subheader("Actual vs Backtested Forecast")
    detail_choice = st.selectbox(
        "View", ['P&L line'] + sorted(coa['account_name'].unique()),
        format_func=lambda v: v,
    )

    if detail_choice == 'P&L line':
        line_choice = st.selectbox("P&L line", pl_lines, key="bt_pl_line")
        detail = pl_ape_df[pl_ape_df['pl_line'] == line_choice].sort_values('month')
        y_actual, y_forecast = detail['actual'], detail['forecast']
        x = detail['month']
    else:
        acct_code = coa.loc[coa['account_name'] == detail_choice, 'account_code'].iloc[0]
        detail = backtest[backtest['account_code'] == acct_code].sort_values('month')
        y_actual, y_forecast = detail['actual'], detail['forecast']
        x = detail['month']

    fig8 = go.Figure()
    fig8.add_trace(go.Scatter(x=x, y=y_actual, mode='lines+markers', name='Actual'))
    fig8.add_trace(go.Scatter(x=x, y=y_forecast, mode='lines+markers', name='Backtested Forecast', line=dict(dash='dash')))
    fig8.update_layout(yaxis_title="Amount ($)", xaxis_title="Month", title=f"{detail_choice} — Actual vs Backtested Forecast")
    st.plotly_chart(fig8, use_container_width=True)


# ------------------------------------------------- Rolling Budget page ----

elif page == "Rolling Budget":
    st.title("Rolling Budget")
    st.caption(
        "A static annual budget is set once and goes stale. A rolling budget keeps a "
        "fixed forward horizon, re-budgeted at every close, so the planning window "
        "never shrinks."
    )

    ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1])
    as_of = ctrl1.selectbox(
        "Roll from close of", all_months, index=len(all_months) - 1, key="rb_asof",
        help="Only actuals up to and including this month are used.",
    )
    horizon = ctrl2.slider("Horizon (months)", 6, 24, 12, key="rb_horizon")
    trend_window = ctrl3.slider("Trend window", 12, 60, 36, step=6, key="rb_window",
                                help="Months of history behind the trend fit.")

    st.markdown("**Growth targets** — override the fitted trend with a management assumption. Leave at 0 to use the trend.")
    g1, g2, g3 = st.columns(3)
    g_rev = g1.slider("Revenue %/yr", -20, 30, 0, key="rb_g_rev") / 100
    g_cogs = g2.slider("COGS %/yr", -20, 30, 0, key="rb_g_cogs") / 100
    g_opex = g3.slider("OpEx %/yr", -20, 30, 0, key="rb_g_opex") / 100

    growth_items = tuple(
        (t, r) for t, r in
        (("Revenue", g_rev), ("COGS", g_cogs), ("OpEx", g_opex))
        if r != 0
    )

    rb, rb_diag = build_rolling(as_of, horizon, trend_window, growth_items)
    rb_m = fc.attach_coa(rb, coa)
    rb_months = sorted(rb_m["month"].unique())
    rb_pl = fc.pl_by_month(rb_m, rb_months)

    # --- headline numbers ---
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Horizon revenue", f"${rb_pl['revenue'].sum():,.0f}")
    k2.metric("Horizon net income", f"${rb_pl['net_income'].sum():,.0f}")
    k3.metric("Gross margin", f"{rb_pl['gross_profit'].sum() / rb_pl['revenue'].sum() * 100:.1f}%")
    k4.metric("Net margin", f"{rb_pl['net_income'].sum() / rb_pl['revenue'].sum() * 100:.1f}%")

    # --- history + horizon chart ---
    rb_metric = st.selectbox(
        "Metric to chart", ["revenue", "gross_profit", "ebit", "net_income"],
        format_func=lambda m: m.replace("_", " ").title(), key="rb_metric",
    )

    hist_months = [m for m in all_months if m <= as_of][-24:]
    hist = trend_table(actuals_m, hist_months)

    figrb = go.Figure()
    figrb.add_trace(go.Scatter(
        x=hist["month"], y=hist[rb_metric],
        mode="lines+markers", name="Actual",
    ))
    bridge_x = [hist["month"].iloc[-1]] + list(rb_pl["month"])
    bridge_y = [hist[rb_metric].iloc[-1]] + list(rb_pl[rb_metric])
    figrb.add_trace(go.Scatter(
        x=bridge_x, y=bridge_y, mode="lines+markers",
        name="Rolling budget", line=dict(dash="dash"),
    ))
    figrb.update_layout(
        yaxis_title="Amount ($)", xaxis_title="Month",
        title=f"{rb_metric.replace('_', ' ').title()} — actuals through {as_of}, budgeted {horizon} months forward",
    )
    st.plotly_chart(figrb, use_container_width=True)

    # --- P&L rollup ---
    st.subheader("P&L Rollup — Budget Horizon")
    rb_tbl = rb_pl[["month", "revenue", "cogs", "gross_profit", "opex", "ebit", "non_op", "net_income"]].rename(
        columns={
            "month": "Month", "revenue": "Revenue", "cogs": "COGS",
            "gross_profit": "Gross Profit", "opex": "OpEx", "ebit": "EBIT",
            "non_op": "Non-op", "net_income": "Net Income",
        }
    )
    rb_tbl = fmt_currency(rb_tbl, ["Revenue", "COGS", "Gross Profit", "OpEx", "EBIT", "Non-op", "Net Income"])
    st.dataframe(rb_tbl, use_container_width=True, hide_index=True)

    # --- seasonality ---
    st.subheader("Seasonality Detected")
    st.caption(
        "Seasonal indices come from a 2x12 centred moving average of each account's "
        "history. Spread is the gap between the strongest and weakest month."
    )
    seas = rb_diag.sort_values("seasonal_spread", ascending=False).head(10).copy()
    seas = seas.merge(coa[["account_code", "account_name"]], on="account_code")
    seas["Peak"] = seas["peak_month"].map(lambda m: pd.Period(f"2024-{int(m):02d}").strftime("%b"))
    seas["Trough"] = seas["trough_month"].map(lambda m: pd.Period(f"2024-{int(m):02d}").strftime("%b"))
    seas_show = seas[["account_name", "account_type", "seasonal_spread", "Peak", "Trough", "basis"]].rename(
        columns={
            "account_name": "Account", "account_type": "Type",
            "seasonal_spread": "Spread", "basis": "Projection basis",
        }
    )
    st.dataframe(seas_show, use_container_width=True, hide_index=True)

    # --- version history: drift and accuracy ---
    stored = load_stored_versions()
    if stored is None or stored["version_month"].nunique() < 2:
        st.info(
            "Only one budget version is stored, so there is no drift to measure yet. "
            "Run `python rolling_budget.py --backfill 6` to build a version history "
            "from past closes."
        )
    else:
        st.subheader("Budget Drift Across Versions")
        st.caption(
            "Each roll is version-stamped, so the same target month can be compared "
            "as it was budgeted at successive closes. Cost lines creeping up, or "
            "revenue targets quietly falling, is how sandbagging shows in the numbers."
        )

        drift = drift_report(stored, coa)
        drift_lines = drift[drift["pl_line"].isin(["Revenue", "COGS", "OpEx"])]

        figd = px.line(
            drift_lines, x="target_month", y="drift_pct", color="pl_line", markers=True,
            labels={"target_month": "Target month", "drift_pct": "Drift %", "pl_line": "P&L line"},
            title="Change from the first budgeted view of a month to the latest",
        )
        figd.add_hline(y=0, line_dash="dot", opacity=0.4)
        st.plotly_chart(figd, use_container_width=True)

        drift_show = drift_lines[
            ["target_month", "pl_line", "first_version", "first_budget",
             "latest_version", "latest_budget", "drift", "drift_pct", "revisions"]
        ].rename(columns={
            "target_month": "Month", "pl_line": "Line", "first_version": "First set",
            "first_budget": "First budget", "latest_version": "Latest set",
            "latest_budget": "Latest budget", "drift": "Drift",
            "drift_pct": "Drift %", "revisions": "Revisions",
        })
        drift_show["Drift %"] = drift_show["Drift %"].map(lambda v: f"{v:.1f}%")
        drift_show = fmt_currency(drift_show, ["First budget", "Latest budget", "Drift"])
        st.dataframe(drift_show, use_container_width=True, hide_index=True)

        # --- accuracy against the budget in force ---
        in_force = budget_in_force(stored)
        acc = actuals.merge(in_force, on=["account_code", "month"], suffixes=("_actual", "_budget"))
        if not acc.empty:
            st.subheader("Accuracy — Actuals vs the Budget In Force")
            st.caption(
                "Each month is measured against the newest version published before it "
                "began. Comparing against a budget rolled after the fact would be "
                "marking your own homework."
            )
            acc_m = fc.attach_coa(acc.rename(columns={"amount_actual": "amount"}), coa)
            acc_m["amount_budget"] = acc["amount_budget"].values

            rows = []
            for m in sorted(acc_m["month"].unique()):
                blk = acc_m[acc_m["month"] == m]
                b = fc.pl_rollup(blk, amount_col="amount_budget")
                a = fc.pl_rollup(blk, amount_col="amount")
                rows.append({
                    "Month": m,
                    "Set at": blk["version_month"].iloc[0],
                    "Budget revenue": b["revenue"],
                    "Actual revenue": a["revenue"],
                    "Variance": a["revenue"] - b["revenue"],
                    "Error %": abs((b["revenue"] - a["revenue"]) / a["revenue"] * 100) if a["revenue"] else 0,
                })
            acc_tbl = pd.DataFrame(rows)
            mape = acc_tbl["Error %"].mean()

            m1, m2 = st.columns(2)
            m1.metric("Revenue MAPE", f"{mape:.2f}%",
                      help="Mean absolute percentage error of the budget in force.")
            m2.metric("Months measured", len(acc_tbl))

            acc_tbl["Error %"] = acc_tbl["Error %"].map(lambda v: f"{v:.1f}%")
            acc_tbl = fmt_currency(acc_tbl, ["Budget revenue", "Actual revenue", "Variance"])
            st.dataframe(acc_tbl, use_container_width=True, hide_index=True)
