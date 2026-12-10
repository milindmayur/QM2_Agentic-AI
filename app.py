"""E-Commerce Profitability & Management Decision-Support Web Application."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    ScenarioParams,
    build_action_priorities,
    build_segment_summary,
    compute_kpis,
    generate_management_insights,
    goal_seek,
    load_and_clean_csv,
    simulate_scenario,
)

st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }
    .hero-banner h1 {
        color: #FFFFFF !important;
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        color: #CBD5E1;
        font-size: 0.98rem;
        margin: 0;
    }
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.82rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
    }
    [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 0.25rem;
    }
    [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }
    .onboarding-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #2563EB;
        border-radius: 12px;
        padding: 1.5rem 1.75rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        margin-top: 0.5rem;
    }
    .onboarding-card h3 {
        margin-top: 0;
        color: #0F172A;
    }
</style>
"""


def clear_session_data() -> None:
    """Clear all uploaded dataset and derived session state."""
    for key in list(st.session_state.keys()):
        if key.startswith(("df_", "dq_", "upload_sig", "flt_", "scen_", "gs_")):
            del st.session_state[key]


def render_header() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero-banner">
            <h1>E-Commerce Profitability &amp; Decision-Support Studio</h1>
            <p>Diagnostic analytics, exact financial reconciliation, what-if scenario modeling, and bounded goal-seeking.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "**Privacy Notice:** This is a public classroom application. Do not upload confidential, "
        "proprietary, or personal customer data. Uploaded files are processed strictly in server "
        "memory for your current session and are not saved to disk or shared across sessions."
    )


def handle_upload() -> tuple[pd.DataFrame | None, object | None]:
    uploaded_file = st.sidebar.file_uploader(
        "Upload Order Dataset (CSV)",
        type=["csv"],
        help="Upload any compatible e-commerce orders CSV file.",
    )

    if uploaded_file is None:
        clear_session_data()
        return None, None

    file_bytes = uploaded_file.getvalue()
    sig = (uploaded_file.name, len(file_bytes), hashlib.sha256(file_bytes).hexdigest())

    if st.session_state.get("upload_sig") != sig:
        clear_session_data()
        try:
            df, report = load_and_clean_csv(file_bytes)
        except ValueError as err:
            st.error(f"Invalid dataset: {err}")
            return None, None
        st.session_state["upload_sig"] = sig
        st.session_state["df_clean"] = df
        st.session_state["dq_report"] = report

    return st.session_state.get("df_clean"), st.session_state.get("dq_report")


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Segment Filters")

    min_date = df["Order_Date"].min().date()
    max_date = df["Order_Date"].max().date()
    date_range = st.sidebar.date_input(
        "Order Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="flt_dates",
    )

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_date, max_date

    cities = sorted(df["City"].unique().tolist())
    sel_cities = st.sidebar.multiselect("City", cities, default=cities, key="flt_cities")

    categories = sorted(df["Category"].unique().tolist())
    sel_cats = st.sidebar.multiselect("Category", categories, default=categories, key="flt_cats")

    avail_products = sorted(df.loc[df["Category"].isin(sel_cats), "Product"].unique().tolist()) if sel_cats else []
    sel_prods = st.sidebar.multiselect("Product", avail_products, default=avail_products, key="flt_prods")

    channels = sorted(df["Sales_Channel"].unique().tolist())
    sel_channels = st.sidebar.multiselect("Sales Channel", channels, default=channels, key="flt_channels")

    campaigns = sorted(df["Campaign"].unique().tolist())
    sel_campaigns = st.sidebar.multiselect("Campaign", campaigns, default=campaigns, key="flt_campaigns")

    ret_status = st.sidebar.radio(
        "Return Status",
        ["All Orders", "Non-Returned Only", "Returned Only"],
        index=0,
        key="flt_ret",
    )

    mask = (
        (df["Order_Date"].dt.date >= start_d)
        & (df["Order_Date"].dt.date <= end_d)
        & df["City"].isin(sel_cities)
        & df["Category"].isin(sel_cats)
        & df["Product"].isin(sel_prods)
        & df["Sales_Channel"].isin(sel_channels)
        & df["Campaign"].isin(sel_campaigns)
    )
    if ret_status == "Non-Returned Only":
        mask &= ~df["Is_Returned"]
    elif ret_status == "Returned Only":
        mask &= df["Is_Returned"]

    return df.loc[mask].copy()


def render_overview_tab(df_flt: pd.DataFrame) -> None:
    kpis = compute_kpis(df_flt)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Orders", f"{kpis['orders']:,}", f"{kpis['units']:,} units")
    c2.metric("Booked Net Sales", f"₹{kpis['net_sales']:,.0f}", f"Gross ₹{kpis['gross_sales']:,.0f}")
    c3.metric("Realized Revenue", f"₹{kpis['realized_revenue']:,.0f}", f"-₹{kpis['refunded_sales']:,.0f} returned")
    c4.metric(
        "Contribution Profit",
        f"₹{kpis['contribution_profit']:,.0f}",
        f"{kpis['margin_realized_pct']:.2f}% of Realized Rev",
    )

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Avg Discount", f"{kpis['avg_discount_pct']:.2f}%", f"-₹{kpis['discount_amount']:,.0f}")
    c6.metric("Return Rate", f"{kpis['return_rate_pct']:.2f}%")
    c7.metric("Late Delivery Rate", f"{kpis['late_delivery_rate_pct']:.2f}%")
    rating_str = f"{kpis['avg_rating']:.2f} / 5.0" if not np.isnan(kpis["avg_rating"]) else "N/A"
    c8.metric("Avg Customer Rating", rating_str)

    st.subheader("Financial Reconciliation (Exact Waterfall)")
    col_wf, col_tbl = st.columns([3, 2])

    with col_wf:
        wf_fig = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=[
                    "absolute", "relative", "total", "relative", "total",
                    "relative", "relative", "relative", "total",
                ],
                x=[
                    "Gross Sales", "Discounts", "Booked Net Sales", "Refunded Returns",
                    "Realized Revenue", "COGS (All Orders)", "Delivery Cost",
                    "Return Handling", "Contribution Profit",
                ],
                y=[
                    kpis["gross_sales"],
                    -kpis["discount_amount"],
                    0,
                    -kpis["refunded_sales"],
                    0,
                    -kpis["cogs"],
                    -kpis["delivery_cost"],
                    -kpis["return_handling_cost"],
                    0,
                ],
                connector={"line": {"color": "#888"}},
            )
        )
        wf_fig.update_layout(
            template="plotly_white",
            height=400,
            margin=dict(t=20, b=20, l=20, r=20),
            yaxis_title="INR (₹)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(wf_fig, use_container_width=True)

    with col_tbl:
        recon_rows = [
            ("Gross Sales (Units × List Price)", kpis["gross_sales"]),
            ("Less: Promotional Discounts", -kpis["discount_amount"]),
            ("= Booked Net Sales", kpis["net_sales"]),
            ("Less: Returned Order Net Sales (Refunded)", -kpis["refunded_sales"]),
            ("= Realized Revenue (Non-Returned Orders)", kpis["realized_revenue"]),
            ("Less: Product Cost / COGS (All Orders)", -kpis["cogs"]),
            ("Less: Outbound Delivery Cost", -kpis["delivery_cost"]),
            ("Less: Return Handling Cost", -kpis["return_handling_cost"]),
            ("= Contribution Profit", kpis["contribution_profit"]),
        ]
        recon_df = pd.DataFrame(recon_rows, columns=["Line Item", "Amount (INR)"])
        st.dataframe(
            recon_df.style.format({"Amount (INR)": "₹{:,.2f}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            f"**Margin Definitions:** Primary **Contribution Margin** = Contribution Profit / Realized Revenue "
            f"(**{kpis['margin_realized_pct']:.2f}%**). On Booked Net Sales, margin is **{kpis['margin_net_pct']:.2f}%**. "
            "Returned orders incur COGS, outbound delivery, and return handling costs with ₹0 realized revenue."
        )

    # Daily trend
    daily = (
        df_flt.groupby("Order_Date", as_index=False)
        .agg(Realized_Revenue_INR=("Realized_Revenue_INR", "sum"), Contribution_Profit_INR=("Contribution_Profit_INR", "sum"))
        .sort_values("Order_Date")
    )
    if len(daily) > 1:
        st.subheader("Daily Realized Revenue & Contribution Profit Trend")
        trend_fig = px.line(
            daily,
            x="Order_Date",
            y=["Realized_Revenue_INR", "Contribution_Profit_INR"],
            color_discrete_sequence=["#2563EB", "#10B981"],
            template="plotly_white",
            labels={"value": "INR (₹)", "Order_Date": "Order Date", "variable": "Metric"},
        )
        trend_fig.update_layout(height=320, margin=dict(t=20, b=20), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(trend_fig, use_container_width=True)

    st.subheader("Management Insights")
    for bullet in generate_management_insights(df_flt):
        st.markdown(f"- {bullet}")


def render_diagnostics_tab(df_flt: pd.DataFrame) -> None:
    dim = st.selectbox(
        "Analyze Profitability by Dimension",
        ["Campaign", "Category", "Sales_Channel", "City", "Product"],
        index=0,
    )
    seg_df = build_segment_summary(df_flt, dim)

    c1, c2 = st.columns(2)
    with c1:
        fig_prof = px.bar(
            seg_df,
            x=dim,
            y="Contribution_Profit_INR",
            color="Profit_Margin_Pct",
            color_continuous_scale="RdYlGn",
            template="plotly_white",
            title=f"Contribution Profit & Margin (%) by {dim.replace('_', ' ')}",
            labels={"Contribution_Profit_INR": "Contribution Profit (₹)", "Profit_Margin_Pct": "Margin %"},
        )
        fig_prof.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_prof, use_container_width=True)

    with c2:
        fig_drv = px.scatter(
            seg_df,
            x="Avg_Discount_Pct",
            y="Profit_Margin_Pct",
            size="Orders",
            color="Return_Rate_Pct",
            hover_name=dim,
            color_continuous_scale="Reds",
            template="plotly_white",
            title=f"Discount % vs Profit Margin % (size = Orders, color = Return Rate %)",
            labels={"Avg_Discount_Pct": "Avg Discount (%)", "Profit_Margin_Pct": "Profit Margin (%)", "Return_Rate_Pct": "Return Rate %"},
        )
        fig_drv.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_drv, use_container_width=True)

    st.dataframe(
        seg_df.style.format({
            "Orders": "{:,}",
            "Units": "{:,}",
            "Gross_Sales_INR": "₹{:,.0f}",
            "Net_Sales_INR": "₹{:,.0f}",
            "Realized_Revenue_INR": "₹{:,.0f}",
            "COGS_INR": "₹{:,.0f}",
            "Delivery_Cost_INR": "₹{:,.0f}",
            "Return_Handling_Cost_INR": "₹{:,.0f}",
            "Contribution_Profit_INR": "₹{:,.0f}",
            "Avg_Discount_Pct": "{:.2f}%",
            "Return_Rate_Pct": "{:.2f}%",
            "Late_Delivery_Pct": "{:.2f}%",
            "Avg_Rating": "{:.2f}",
            "Profit_Margin_Pct": "{:.2f}%",
            "Profit_Share_Pct": "{:.1f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )

    c3, c4 = st.columns(2)
    with c3:
        ret_df = df_flt.loc[df_flt["Is_Returned"] & df_flt["Return_Reason"].notna()]
        if not ret_df.empty:
            rr = (
                ret_df.groupby("Return_Reason", as_index=False)
                .agg(Returns=("Order_ID", "count"), Profit_Loss=("Contribution_Profit_INR", "sum"))
                .sort_values("Returns", ascending=False)
            )
            fig_rr = px.bar(
                rr,
                x="Return_Reason",
                y="Returns",
                color="Profit_Loss",
                color_continuous_scale="Reds_r",
                template="plotly_white",
                title="Returned Orders by Stated Reason",
                labels={"Return_Reason": "Return Reason", "Returns": "Returned Orders", "Profit_Loss": "Contribution Loss (₹)"},
            )
            fig_rr.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_rr, use_container_width=True)
        else:
            st.info("No returned orders with stated reasons in the current filter selection.")

    with c4:
        deliv_df = df_flt.assign(
            Delivery_Status=np.where(df_flt["Is_Late"], "Late Delivery", "On-Time Delivery")
        )
        deliv_grp = deliv_df.groupby("Delivery_Status", as_index=False).agg(
            Orders=("Order_ID", "count"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        fig_del = px.bar(
            deliv_grp,
            x="Delivery_Status",
            y="Return_Rate_Pct",
            text=deliv_grp["Return_Rate_Pct"].map(lambda v: f"{v:.1f}%"),
            color="Delivery_Status",
            color_discrete_map={"On-Time Delivery": "#10B981", "Late Delivery": "#EF4444"},
            template="plotly_white",
            title="Return Rate: On-Time vs Late Deliveries",
            labels={"Return_Rate_Pct": "Return Rate (%)", "Delivery_Status": ""},
        )
        fig_del.update_layout(height=340, showlegend=False, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_del, use_container_width=True)


def render_scenario_tab(df_flt: pd.DataFrame) -> None:
    st.subheader("What-If Scenario & Sensitivity Analysis")

    scope_dim = st.selectbox("Intervention Scope", ["All Filtered Orders", "By Campaign", "By Category", "By Sales Channel"])
    scope_mask = None
    if scope_dim != "All Filtered Orders":
        col_map = {"By Campaign": "Campaign", "By Category": "Category", "By Sales Channel": "Sales_Channel"}
        col_name = col_map[scope_dim]
        options = sorted(df_flt[col_name].unique().tolist())
        sel_val = st.selectbox(f"Select {col_name.replace('_', ' ')}", options)
        scope_mask = df_flt[col_name] == sel_val

    col_ctrl, col_out = st.columns([1, 2])
    with col_ctrl:
        st.markdown("**Decision Variables**")
        disc_red = st.slider("Reduce Discount (percentage points)", 0.0, 20.0, 0.0, 0.5, key="scen_disc_red")
        disc_cap = st.slider("Max Discount Cap (%)", 10.0, 100.0, 100.0, 1.0, key="scen_disc_cap")
        ret_red = st.slider("Reduce Return Rate (% relative reduction)", 0.0, 60.0, 0.0, 1.0, key="scen_ret_red")
        unit_chg = st.slider("Unit Cost / COGS Change (%)", -25.0, 25.0, 0.0, 0.5, key="scen_unit_chg")
        deliv_chg = st.slider("Delivery Cost Change (%)", -30.0, 30.0, 0.0, 1.0, key="scen_deliv_chg")
        ret_cost_chg = st.slider("Return Handling Cost Change (%)", -50.0, 30.0, 0.0, 1.0, key="scen_ret_cost_chg")
        elasticity = st.slider(
            "Demand Elasticity to Discount (volume sensitivity)",
            0.0, 1.5, 0.0, 0.05,
            help="0.0 = fixed order volume; 0.5 = a 10 pp discount cut reduces volume by 5%.",
            key="scen_elast",
        )

    params = ScenarioParams(
        discount_reduction_pp=disc_red,
        discount_cap_pct=disc_cap,
        return_reduction_pct=ret_red,
        unit_cost_change_pct=unit_chg,
        delivery_cost_change_pct=deliv_chg,
        return_handling_change_pct=ret_cost_chg,
        volume_elasticity=elasticity,
    )
    res = simulate_scenario(df_flt, params, scope_mask)
    base, scen, delta = res["baseline"], res["scenario"], res["delta"]

    with col_out:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Contribution Profit",
            f"₹{scen['contribution_profit']:,.0f}",
            f"₹{delta['contribution_profit']:+,.0f}",
        )
        m2.metric(
            "Profit Margin (Realized)",
            f"{scen['margin_realized_pct']:.2f}%",
            f"{delta['margin_realized_pct']:+.2f} pp",
        )
        m3.metric(
            "Realized Revenue",
            f"₹{scen['realized_revenue']:,.0f}",
            f"₹{delta['realized_revenue']:+,.0f}",
        )
        m4.metric(
            "Return Rate",
            f"{scen['return_rate_pct']:.2f}%",
            f"{delta['return_rate_pct']:+.2f} pp",
            delta_color="inverse",
        )

        comp_df = pd.DataFrame({
            "Metric": ["Booked Net Sales", "Realized Revenue", "COGS", "Delivery Cost", "Return Handling", "Contribution Profit"],
            "Baseline (Actual)": [
                base["net_sales"], base["realized_revenue"], base["cogs"],
                base["delivery_cost"], base["return_handling_cost"], base["contribution_profit"],
            ],
            "Scenario (Hypothetical)": [
                scen["net_sales"], scen["realized_revenue"], scen["cogs"],
                scen["delivery_cost"], scen["return_handling_cost"], scen["contribution_profit"],
            ],
        })
        comp_melt = comp_df.melt(id_vars="Metric", var_name="Case", value_name="INR")
        fig_comp = px.bar(
            comp_melt,
            x="Metric",
            y="INR",
            color="Case",
            barmode="group",
            color_discrete_sequence=["#64748B", "#2563EB"],
            template="plotly_white",
            title="Actual Historical Baseline vs Hypothetical Scenario",
        )
        fig_comp.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_comp, use_container_width=True)

    # Goal-Seeking
    st.divider()
    st.subheader("Goal-Seeking Analysis")
    g1, g2, g3 = st.columns([2, 2, 1])
    with g1:
        gs_metric_label = st.selectbox(
            "Target Metric",
            ["Target Contribution Profit (INR)", "Target Profit Margin (% of Realized Revenue)"],
            key="gs_metric",
        )
        gs_metric = "profit" if "Profit (INR)" in gs_metric_label else "margin_pct"
    with g2:
        default_target = (
            round(base["contribution_profit"] * 1.25, -3)
            if gs_metric == "profit"
            else round(base["margin_realized_pct"] + 5.0, 1)
        )
        gs_target = st.number_input("Target Value", value=float(default_target), key="gs_target")
    with g3:
        st.write("")
        st.write("")
        run_gs = st.button("Find Feasible Plan", type="primary", use_container_width=True)

    if run_gs:
        gs_res = goal_seek(df_flt, gs_metric, gs_target, volume_elasticity=elasticity, scope_mask=scope_mask)
        status = gs_res["status"]
        if status in ("achieved", "already_achieved"):
            st.success(gs_res["message"])
        elif status == "unattainable":
            st.error(gs_res["message"])
        else:
            st.warning(gs_res["message"])

        p = gs_res["params"]
        s_kpis = gs_res["result"]["scenario"]
        st.markdown(
            f"**Suggested Intervention Settings (within bounded limits):** "
            f"Discount reduction: **{p.discount_reduction_pp:.2f} pp** | "
            f"Return rate reduction: **{p.return_reduction_pct:.1f}%** | "
            f"Unit cost change: **{p.unit_cost_change_pct:+.1f}%** | "
            f"Delivery cost change: **{p.delivery_cost_change_pct:+.1f}%** | "
            f"Return handling change: **{p.return_handling_change_pct:+.1f}%** → "
            f"Projected Profit: **₹{s_kpis['contribution_profit']:,.0f}** "
            f"(**{s_kpis['margin_realized_pct']:.2f}%** margin)."
        )

    st.caption(
        "**Model Assumptions & Limitations:** Scenario and goal-seeking outputs are hypothetical estimates, "
        "not guaranteed outcomes. Historical associations (e.g., between high discounts, late deliveries, and returns) "
        "do not establish causation. Interactions between discount changes, volume elasticity, and return reductions "
        "are computed jointly per order to avoid double-counting."
    )


def render_decisions_tab(df_flt: pd.DataFrame) -> None:
    st.subheader("Managerial Action Priorities (Campaign × Category)")
    st.write(
        "Segments are ranked from lowest to highest Contribution Profit so management can focus first on "
        "loss-making or margin-dilutive areas."
    )
    prio = build_action_priorities(df_flt)
    st.dataframe(
        prio.style.format({
            "Orders": "{:,}",
            "Realized_Revenue_INR": "₹{:,.0f}",
            "Contribution_Profit_INR": "₹{:,.0f}",
            "Avg_Discount_Pct": "{:.1f}%",
            "Return_Rate_Pct": "{:.1f}%",
            "Late_Delivery_Pct": "{:.1f}%",
            "Return_Loss_INR": "₹{:,.0f}",
            "Profit_Margin_Pct": "{:.2f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    render_header()
    df, report = handle_upload()

    if df is None or report is None:
        st.markdown(
            """
            <div class="onboarding-card">
                <h3>Get Started</h3>
                <p>Use <strong>Upload Order Dataset (CSV)</strong> in the left sidebar to upload any compatible e-commerce orders CSV file.</p>
                <ul>
                    <li><strong>Executive Overview:</strong> Exact financial waterfall, KPIs, and data-driven Management Insights.</li>
                    <li><strong>Segment &amp; Driver Diagnostics:</strong> Breakdowns by Campaign, Category, Sales Channel, City, and Product.</li>
                    <li><strong>What-If &amp; Goal-Seeking:</strong> Interactive lever simulation and bounded target planning.</li>
                    <li><strong>Decision Support:</strong> Ranked action priorities for management intervention.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    with st.expander("Data Quality & Reconciliation Summary", expanded=False):
        st.write(
            f"- **Valid rows loaded:** {report.total_rows:,}\n"
            f"- **Duplicate Order IDs:** {report.duplicate_order_ids:,}\n"
            f"- **Standardized city names (e.g., Bangalore → Bengaluru):** {report.standardized_cities:,}\n"
            f"- **Missing customer ratings (excluded from rating averages):** {report.missing_ratings:,}\n"
            f"- **Dropped rows (invalid dates / critical numerics):** {report.invalid_dates_dropped + report.invalid_numeric_rows_dropped:,}\n"
            f"- **Max financial reconciliation discrepancy:** ₹{report.max_reconciliation_diff:.6f}"
        )

    df_flt = apply_filters(df)
    if df_flt.empty:
        st.warning("No orders match the selected filters. Adjust or reset your filter selections in the sidebar.")
        return

    tab1, tab2, tab3, tab4 = st.tabs([
        "Executive Overview",
        "Segment & Driver Diagnostics",
        "What-If & Goal-Seeking",
        "Decision Support",
    ])
    with tab1:
        render_overview_tab(df_flt)
    with tab2:
        render_diagnostics_tab(df_flt)
    with tab3:
        render_scenario_tab(df_flt)
    with tab4:
        render_decisions_tab(df_flt)


if __name__ == "__main__":
    main()
