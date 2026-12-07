"""Core data preparation, financial reconciliation, diagnostics, and scenario engine."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "Order_ID",
    "Order_Date",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Contribution_Profit_INR",
]

OPTIONAL_COLUMNS = [
    "Order_Hour",
    "Delivery_Distance_km",
    "Return_Reason",
    "Customer_Rating",
]

NUMERIC_COLUMNS = [
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Contribution_Profit_INR",
]

CITY_ALIASES = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
}


@dataclass
class DataQualityReport:
    total_rows: int
    duplicate_order_ids: int
    standardized_cities: int
    missing_ratings: int
    invalid_dates_dropped: int
    invalid_numeric_rows_dropped: int
    max_reconciliation_diff: float


@dataclass
class ScenarioParams:
    discount_reduction_pp: float = 0.0
    discount_cap_pct: float = 100.0
    return_reduction_pct: float = 0.0
    unit_cost_change_pct: float = 0.0
    delivery_cost_change_pct: float = 0.0
    return_handling_change_pct: float = 0.0
    volume_elasticity: float = 0.0


def load_and_clean_csv(file_bytes: bytes) -> tuple[pd.DataFrame, DataQualityReport]:
    """Read CSV bytes in memory, validate schema, clean obvious issues, and compute helper fields."""
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("The uploaded CSV contains headers but no data rows.")

    df.columns = [str(c).strip() for c in df.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    df = df.copy()

    for col in ["Order_ID", "City", "Category", "Product", "Sales_Channel", "Campaign", "Returned"]:
        df[col] = df[col].astype(str).str.strip()

    # Standardize known city aliases (e.g., Bangalore -> Bengaluru)
    city_lower = df["City"].str.lower()
    alias_mask = city_lower.isin(CITY_ALIASES.keys())
    standardized_cities = int(alias_mask.sum())
    df["City"] = np.where(alias_mask, city_lower.map(CITY_ALIASES), df["City"])

    # Parse dates and numeric columns
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_dates = int(df["Order_Date"].isna().sum())

    for col in NUMERIC_COLUMNS + [c for c in ["Order_Hour", "Delivery_Distance_km", "Customer_Rating"] if c in df.columns]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    critical_numeric = [
        "Units", "List_Price_INR", "Discount_Pct", "Gross_Sales_INR",
        "Net_Sales_INR", "Unit_Cost_INR", "Delivery_Cost_INR",
        "Return_Handling_Cost_INR", "Promised_Delivery_Hours",
        "Actual_Delivery_Hours", "Contribution_Profit_INR",
    ]
    valid_mask = df["Order_Date"].notna() & df[critical_numeric].notna().all(axis=1)
    invalid_numeric_rows = int((~valid_mask).sum()) - invalid_dates
    invalid_numeric_rows = max(0, invalid_numeric_rows)
    df = df.loc[valid_mask].copy()

    if df.empty:
        raise ValueError("No valid rows remain after validating dates and numeric columns.")

    # Normalize Returned flag
    ret_norm = df["Returned"].str.lower()
    if not ret_norm.isin(["yes", "no", "true", "false", "1", "0"]).all():
        bad_vals = sorted(df.loc[~ret_norm.isin(["yes", "no", "true", "false", "1", "0"]), "Returned"].unique())
        raise ValueError(f"Invalid values in 'Returned' column: {bad_vals[:5]}")
    df["Is_Returned"] = ret_norm.isin(["yes", "true", "1"])
    df["Returned"] = np.where(df["Is_Returned"], "Yes", "No")

    if "Return_Reason" not in df.columns:
        df["Return_Reason"] = np.nan
    else:
        df["Return_Reason"] = df["Return_Reason"].replace({"": np.nan, "nan": np.nan, "None": np.nan})

    if "Customer_Rating" not in df.columns:
        df["Customer_Rating"] = np.nan

    duplicate_order_ids = int(df["Order_ID"].duplicated().sum())
    missing_ratings = int(df["Customer_Rating"].isna().sum())

    # Derived financial & operational columns
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["COGS_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Realized_Revenue_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Refunded_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["Delivery_Delay_Hours"] = df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    df["Is_Late"] = df["Delivery_Delay_Hours"] > 0

    reconciled_profit = np.where(
        df["Is_Returned"],
        -(df["COGS_INR"] + df["Delivery_Cost_INR"] + df["Return_Handling_Cost_INR"]),
        df["Net_Sales_INR"] - df["COGS_INR"] - df["Delivery_Cost_INR"] - df["Return_Handling_Cost_INR"],
    )
    max_diff = float((df["Contribution_Profit_INR"] - reconciled_profit).abs().max())

    report = DataQualityReport(
        total_rows=len(df),
        duplicate_order_ids=duplicate_order_ids,
        standardized_cities=standardized_cities,
        missing_ratings=missing_ratings,
        invalid_dates_dropped=invalid_dates,
        invalid_numeric_rows_dropped=invalid_numeric_rows,
        max_reconciliation_diff=max_diff,
    )
    return df, report


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute core financial and operational KPIs for a dataframe slice."""
    if df.empty:
        return {
            "orders": 0,
            "units": 0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_revenue": 0.0,
            "cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "margin_realized_pct": 0.0,
            "margin_net_pct": 0.0,
            "return_rate_pct": 0.0,
            "late_delivery_rate_pct": 0.0,
            "avg_discount_pct": 0.0,
            "avg_rating": float("nan"),
        }

    gross_sales = float(df["Gross_Sales_INR"].sum())
    net_sales = float(df["Net_Sales_INR"].sum())
    discount_amount = float(df["Discount_Amount_INR"].sum())
    refunded_sales = float(df["Refunded_Sales_INR"].sum())
    realized_revenue = float(df["Realized_Revenue_INR"].sum())
    cogs = float(df["COGS_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    profit = float(df["Contribution_Profit_INR"].sum())

    margin_realized = (profit / realized_revenue * 100.0) if realized_revenue > 0 else 0.0
    margin_net = (profit / net_sales * 100.0) if net_sales > 0 else 0.0

    return {
        "orders": int(len(df)),
        "units": int(df["Units"].sum()),
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "net_sales": net_sales,
        "refunded_sales": refunded_sales,
        "realized_revenue": realized_revenue,
        "cogs": cogs,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "contribution_profit": profit,
        "margin_realized_pct": margin_realized,
        "margin_net_pct": margin_net,
        "return_rate_pct": float(df["Is_Returned"].mean() * 100.0),
        "late_delivery_rate_pct": float(df["Is_Late"].mean() * 100.0),
        "avg_discount_pct": float(df["Discount_Pct"].mean()),
        "avg_rating": float(df["Customer_Rating"].mean()) if df["Customer_Rating"].notna().any() else float("nan"),
    }


def build_segment_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate financial and operational metrics by a dimension."""
    if df.empty:
        return pd.DataFrame()

    grp = df.groupby(group_col, dropna=False).agg(
        Orders=("Order_ID", "count"),
        Units=("Units", "sum"),
        Gross_Sales_INR=("Gross_Sales_INR", "sum"),
        Net_Sales_INR=("Net_Sales_INR", "sum"),
        Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
        COGS_INR=("COGS_INR", "sum"),
        Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
        Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
        Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
        Avg_Discount_Pct=("Discount_Pct", "mean"),
        Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
        Late_Delivery_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
        Avg_Rating=("Customer_Rating", "mean"),
    ).reset_index()

    grp["Profit_Margin_Pct"] = np.where(
        grp["Realized_Revenue_INR"] > 0,
        grp["Contribution_Profit_INR"] / grp["Realized_Revenue_INR"] * 100.0,
        0.0,
    )
    grp["Profit_Share_Pct"] = (
        grp["Contribution_Profit_INR"] / grp["Contribution_Profit_INR"].sum() * 100.0
        if grp["Contribution_Profit_INR"].sum() != 0
        else 0.0
    )
    return grp.sort_values("Contribution_Profit_INR", ascending=False).reset_index(drop=True)


def generate_management_insights(df: pd.DataFrame) -> list[str]:
    """Generate data-driven management insights strictly from the filtered dataset."""
    if df.empty:
        return ["No orders match the current filter selection."]

    kpis = compute_kpis(df)
    insights: list[str] = []

    insights.append(
        f"**Overall Profitability**: Across **{kpis['orders']:,}** orders, booked net sales are "
        f"**₹{kpis['net_sales']:,.0f}** (after **₹{kpis['discount_amount']:,.0f}** in discounts), "
        f"of which **₹{kpis['realized_revenue']:,.0f}** is realized revenue after **₹{kpis['refunded_sales']:,.0f}** "
        f"in returned orders. Contribution profit is **₹{kpis['contribution_profit']:,.0f}** "
        f"(**{kpis['margin_realized_pct']:.2f}%** of realized revenue; **{kpis['margin_net_pct']:.2f}%** of booked net sales)."
    )

    for dim, label in [("Campaign", "campaign"), ("Category", "category"), ("Sales_Channel", "sales channel"), ("City", "city")]:
        seg = build_segment_summary(df, dim)
        if len(seg) >= 2:
            best = seg.iloc[0]
            worst = seg.iloc[-1]
            insights.append(
                f"**{dim.replace('_', ' ')} Spread**: **{best[dim]}** leads with "
                f"**₹{best['Contribution_Profit_INR']:,.0f}** profit (**{best['Profit_Margin_Pct']:.1f}%** margin, "
                f"{best['Return_Rate_Pct']:.1f}% returns, {best['Avg_Discount_Pct']:.1f}% avg discount), whereas "
                f"**{worst[dim]}** trails at **₹{worst['Contribution_Profit_INR']:,.0f}** profit "
                f"(**{worst['Profit_Margin_Pct']:.1f}%** margin, {worst['Return_Rate_Pct']:.1f}% returns, "
                f"{worst['Avg_Discount_Pct']:.1f}% avg discount)."
            )

    # Return impact
    ret_df = df.loc[df["Is_Returned"]]
    if not ret_df.empty:
        ret_loss = float(ret_df["Contribution_Profit_INR"].sum())
        top_reason_series = ret_df["Return_Reason"].dropna()
        reason_note = ""
        if not top_reason_series.empty:
            top_reason = top_reason_series.value_counts().index[0]
            top_count = int(top_reason_series.value_counts().iloc[0])
            share = top_count / len(ret_df) * 100.0
            reason_note = f" The most common stated reason is **{top_reason}** ({share:.1f}% of returns)."
        insights.append(
            f"**Return Drag**: **{kpis['return_rate_pct']:.2f}%** of orders ({len(ret_df):,} orders) were returned, "
            f"creating **₹{abs(ret_loss):,.0f}** in direct negative contribution from unrecovered COGS, outbound delivery, "
            f"and return handling costs.{reason_note}"
        )

    # Late delivery association
    late_df = df.loc[df["Is_Late"]]
    ontime_df = df.loc[~df["Is_Late"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret = float(late_df["Is_Returned"].mean() * 100.0)
        ontime_ret = float(ontime_df["Is_Returned"].mean() * 100.0)
        late_rat = float(late_df["Customer_Rating"].mean()) if late_df["Customer_Rating"].notna().any() else float("nan")
        ontime_rat = float(ontime_df["Customer_Rating"].mean()) if ontime_df["Customer_Rating"].notna().any() else float("nan")
        rat_text = (
            f" and lower average ratings (**{late_rat:.2f}** vs **{ontime_rat:.2f}**)"
            if not np.isnan(late_rat) and not np.isnan(ontime_rat)
            else ""
        )
        insights.append(
            f"**Delivery Performance**: **{kpis['late_delivery_rate_pct']:.1f}%** of orders arrived after the promised window. "
            f"Late orders show a **{late_ret:.1f}%** return rate vs **{ontime_ret:.1f}%** for on-time orders{rat_text} "
            f"(observed association, not proven causation)."
        )

    return insights


def simulate_scenario(
    df: pd.DataFrame,
    params: ScenarioParams,
    scope_mask: pd.Series | None = None,
) -> dict[str, Any]:
    """Simulate what-if scenario on df (optionally scoped to scope_mask) without double-counting.

    When all ScenarioParams are at their neutral defaults (0 changes, cap >= 100),
    this reproduces the exact historical baseline.
    """
    if df.empty:
        base = compute_kpis(df)
        return {"baseline": base, "scenario": base, "delta": {k: 0.0 for k in base}}

    if scope_mask is None:
        in_scope = np.ones(len(df), dtype=bool)
    else:
        in_scope = scope_mask.to_numpy(dtype=bool)

    old_disc = df["Discount_Pct"].to_numpy(dtype=float)
    new_disc = old_disc.copy()
    if params.discount_cap_pct < 100.0:
        new_disc = np.where(in_scope, np.minimum(new_disc, params.discount_cap_pct), new_disc)
    if params.discount_reduction_pp != 0.0:
        new_disc = np.where(in_scope, np.clip(new_disc - params.discount_reduction_pp, 0.0, 95.0), new_disc)

    disc_changed = in_scope & (np.abs(new_disc - old_disc) > 1e-12)
    vol_mult = np.ones(len(df), dtype=float)
    if params.volume_elasticity != 0.0:
        # Positive elasticity means higher discount -> higher volume; cutting discount reduces volume
        vol_mult = np.where(
            disc_changed,
            np.maximum(0.1, 1.0 + params.volume_elasticity * (new_disc - old_disc) / 100.0),
            1.0,
        )

    gross_new = df["Gross_Sales_INR"].to_numpy(dtype=float) * vol_mult
    old_net = df["Net_Sales_INR"].to_numpy(dtype=float)
    denom = np.where(1.0 - old_disc / 100.0 > 1e-9, 1.0 - old_disc / 100.0, 1.0)
    net_new = np.where(
        disc_changed,
        old_net * ((1.0 - new_disc / 100.0) / denom) * vol_mult,
        old_net * vol_mult,
    )

    is_ret = df["Is_Returned"].to_numpy(dtype=bool)
    ret_factor = np.where(in_scope, 1.0 - params.return_reduction_pct / 100.0, 1.0)
    ret_factor = np.clip(ret_factor, 0.0, 2.0)
    p_ret_new = np.where(is_ret, ret_factor, 0.0)

    realized_rev_new = net_new * (1.0 - p_ret_new)
    refunded_new = net_new * p_ret_new

    cogs_mult = np.where(in_scope, 1.0 + params.unit_cost_change_pct / 100.0, 1.0)
    deliv_mult = np.where(in_scope, 1.0 + params.delivery_cost_change_pct / 100.0, 1.0)
    ret_cost_mult = np.where(in_scope, 1.0 + params.return_handling_change_pct / 100.0, 1.0)

    cogs_new = df["COGS_INR"].to_numpy(dtype=float) * vol_mult * cogs_mult
    deliv_new = df["Delivery_Cost_INR"].to_numpy(dtype=float) * vol_mult * deliv_mult
    ret_handling_new = df["Return_Handling_Cost_INR"].to_numpy(dtype=float) * vol_mult * p_ret_new * ret_cost_mult

    profit_new = realized_rev_new - cogs_new - deliv_new - ret_handling_new

    baseline = compute_kpis(df)
    tot_realized = float(realized_rev_new.sum())
    tot_net = float(net_new.sum())
    tot_profit = float(profit_new.sum())
    tot_orders_eq = float(vol_mult.sum())

    scenario = {
        "orders": tot_orders_eq,
        "units": float((df["Units"].to_numpy(dtype=float) * vol_mult).sum()),
        "gross_sales": float(gross_new.sum()),
        "discount_amount": float((gross_new - net_new).sum()),
        "net_sales": tot_net,
        "refunded_sales": float(refunded_new.sum()),
        "realized_revenue": tot_realized,
        "cogs": float(cogs_new.sum()),
        "delivery_cost": float(deliv_new.sum()),
        "return_handling_cost": float(ret_handling_new.sum()),
        "contribution_profit": tot_profit,
        "margin_realized_pct": (tot_profit / tot_realized * 100.0) if tot_realized > 0 else 0.0,
        "margin_net_pct": (tot_profit / tot_net * 100.0) if tot_net > 0 else 0.0,
        "return_rate_pct": float((p_ret_new * vol_mult).sum() / tot_orders_eq * 100.0) if tot_orders_eq > 0 else 0.0,
        "late_delivery_rate_pct": baseline["late_delivery_rate_pct"],
        "avg_discount_pct": float((new_disc * vol_mult).sum() / tot_orders_eq) if tot_orders_eq > 0 else 0.0,
        "avg_rating": baseline["avg_rating"],
    }

    delta = {k: scenario[k] - baseline[k] for k in baseline}
    return {"baseline": baseline, "scenario": scenario, "delta": delta}


def goal_seek(
    df: pd.DataFrame,
    target_metric: str,
    target_value: float,
    volume_elasticity: float = 0.0,
    scope_mask: pd.Series | None = None,
    bounds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Find a feasible intervention combination to reach target_value ('profit' or 'margin_pct').

    Distinguishes:
    - 'already_achieved': baseline >= target_value
    - 'achieved': feasible solution found via proportional scaling + bisection
    - 'unattainable': even maximum allowed interventions (or grid max) cannot reach target
    - 'not_found': target may be achievable in principle, but search did not locate a solution
    """
    if bounds is None:
        bounds = {
            "discount_reduction_pp": 15.0,
            "return_reduction_pct": 50.0,
            "unit_cost_reduction_pct": 15.0,
            "delivery_cost_reduction_pct": 25.0,
            "return_handling_reduction_pct": 40.0,
        }

    base_res = simulate_scenario(df, ScenarioParams(volume_elasticity=volume_elasticity), scope_mask)
    base_val = base_res["baseline"]["contribution_profit"] if target_metric == "profit" else base_res["baseline"]["margin_realized_pct"]

    if base_val >= target_value:
        return {
            "status": "already_achieved",
            "message": f"Current baseline ({base_val:,.2f}) already meets or exceeds the target ({target_value:,.2f}).",
            "params": ScenarioParams(volume_elasticity=volume_elasticity),
            "result": base_res,
            "max_achievable": base_val,
        }

    def eval_alpha(alpha: float) -> tuple[float, ScenarioParams, dict[str, Any]]:
        p = ScenarioParams(
            discount_reduction_pp=alpha * bounds["discount_reduction_pp"],
            discount_cap_pct=100.0,
            return_reduction_pct=alpha * bounds["return_reduction_pct"],
            unit_cost_change_pct=-alpha * bounds["unit_cost_reduction_pct"],
            delivery_cost_change_pct=-alpha * bounds["delivery_cost_reduction_pct"],
            return_handling_change_pct=-alpha * bounds["return_handling_reduction_pct"],
            volume_elasticity=volume_elasticity,
        )
        res = simulate_scenario(df, p, scope_mask)
        val = res["scenario"]["contribution_profit"] if target_metric == "profit" else res["scenario"]["margin_realized_pct"]
        return val, p, res

    # Sample along the ray alpha in [0, 1] to find max achievable and bracket target
    alphas = np.linspace(0.0, 1.0, 21)
    best_val = base_val
    best_alpha = 0.0
    bracket = None

    prev_val = base_val
    for a in alphas[1:]:
        val, _, _ = eval_alpha(float(a))
        if val > best_val:
            best_val = val
            best_alpha = float(a)
        if bracket is None and prev_val < target_value <= val:
            bracket = (float(a - 0.05), float(a))
        prev_val = val

    if bracket is not None:
        lo, hi = bracket
        for _ in range(30):
            mid = (lo + hi) / 2.0
            val, _, _ = eval_alpha(mid)
            if val >= target_value:
                hi = mid
            else:
                lo = mid
        _, p_sol, res_sol = eval_alpha(hi)
        return {
            "status": "achieved",
            "message": f"Feasible balanced intervention plan found at {hi*100:.1f}% of maximum lever limits.",
            "params": p_sol,
            "result": res_sol,
            "max_achievable": best_val,
        }

    # If not reached on the balanced ray, check if it's proven unattainable (when elasticity == 0,
    # profit and margin are strictly increasing in all 5 cost/return/discount-reduction levers,
    # so alpha=1.0 is the global maximum within the box!)
    _, p_max, res_max = eval_alpha(best_alpha)
    if volume_elasticity == 0.0:
        return {
            "status": "unattainable",
            "message": (
                f"Target ({target_value:,.2f}) exceeds the mathematical maximum ({best_val:,.2f}) "
                f"achievable within the configured intervention bounds."
            ),
            "params": p_max,
            "result": res_max,
            "max_achievable": best_val,
        }

    # With positive volume elasticity, cutting discounts could reduce profit if elasticity is very high,
    # so check without discount reduction as well before concluding.
    p_nodisc = ScenarioParams(
        discount_reduction_pp=0.0,
        discount_cap_pct=100.0,
        return_reduction_pct=bounds["return_reduction_pct"],
        unit_cost_change_pct=-bounds["unit_cost_reduction_pct"],
        delivery_cost_change_pct=-bounds["delivery_cost_reduction_pct"],
        return_handling_change_pct=-bounds["return_handling_reduction_pct"],
        volume_elasticity=volume_elasticity,
    )
    res_nodisc = simulate_scenario(df, p_nodisc, scope_mask)
    val_nodisc = res_nodisc["scenario"]["contribution_profit"] if target_metric == "profit" else res_nodisc["scenario"]["margin_realized_pct"]
    if val_nodisc >= target_value:
        # Bisect on non-discount levers
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = (lo + hi) / 2.0
            p_m = ScenarioParams(
                return_reduction_pct=mid * bounds["return_reduction_pct"],
                unit_cost_change_pct=-mid * bounds["unit_cost_reduction_pct"],
                delivery_cost_change_pct=-mid * bounds["delivery_cost_reduction_pct"],
                return_handling_change_pct=-mid * bounds["return_handling_reduction_pct"],
                volume_elasticity=volume_elasticity,
            )
            r_m = simulate_scenario(df, p_m, scope_mask)
            v_m = r_m["scenario"]["contribution_profit"] if target_metric == "profit" else r_m["scenario"]["margin_realized_pct"]
            if v_m >= target_value:
                hi = mid
            else:
                lo = mid
        p_final = ScenarioParams(
            return_reduction_pct=hi * bounds["return_reduction_pct"],
            unit_cost_change_pct=-hi * bounds["unit_cost_reduction_pct"],
            delivery_cost_change_pct=-hi * bounds["delivery_cost_reduction_pct"],
            return_handling_change_pct=-hi * bounds["return_handling_reduction_pct"],
            volume_elasticity=volume_elasticity,
        )
        return {
            "status": "achieved",
            "message": f"Feasible plan found without cutting discounts (at {hi*100:.1f}% of operational lever limits).",
            "params": p_final,
            "result": simulate_scenario(df, p_final, scope_mask),
            "max_achievable": max(best_val, val_nodisc),
        }

    return {
        "status": "not_found",
        "message": (
            f"Search did not find a solution reaching {target_value:,.2f} under the assumed volume elasticity "
            f"({volume_elasticity:.2f}). Best tested value was {max(best_val, val_nodisc):,.2f}."
        ),
        "params": p_nodisc if val_nodisc > best_val else p_max,
        "result": res_nodisc if val_nodisc > best_val else res_max,
        "max_achievable": max(best_val, val_nodisc),
    }


def build_action_priorities(df: pd.DataFrame) -> pd.DataFrame:
    """Rank top problem segments (Campaign x Category) by profit leakage and operational levers."""
    if df.empty:
        return pd.DataFrame()

    grp = df.groupby(["Campaign", "Category"], dropna=False).agg(
        Orders=("Order_ID", "count"),
        Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
        Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
        Avg_Discount_Pct=("Discount_Pct", "mean"),
        Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
        Late_Delivery_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
        Return_Loss_INR=("Contribution_Profit_INR", lambda s: float(s[df.loc[s.index, "Is_Returned"]].sum())),
    ).reset_index()

    grp["Profit_Margin_Pct"] = np.where(
        grp["Realized_Revenue_INR"] > 0,
        grp["Contribution_Profit_INR"] / grp["Realized_Revenue_INR"] * 100.0,
        0.0,
    )

    def recommend_action(row: pd.Series) -> str:
        actions = []
        if row["Avg_Discount_Pct"] >= 25.0:
            actions.append("Cap/reduce promotional discounts")
        if row["Return_Rate_Pct"] >= 15.0:
            actions.append("Address return drivers (sizing/quality)")
        if row["Late_Delivery_Pct"] >= 50.0:
            actions.append("Improve SLA / courier capacity")
        if not actions:
            actions.append("Optimize unit & delivery costs")
        return "; ".join(actions)

    grp["Recommended_Focus"] = grp.apply(recommend_action, axis=1)
    return grp.sort_values(["Contribution_Profit_INR", "Return_Loss_INR"], ascending=[True, True]).reset_index(drop=True)
