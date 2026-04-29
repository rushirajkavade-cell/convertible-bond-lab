"""
Convertible Bond Laboratory — Streamlit Dashboard

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from pricing_engine import (
    BondTerms,
    CallSchedule,
    ConvertibleBond,
    PutSchedule,
    bond_floor,
    compute_greeks,
    conversion_probability,
    macaulay_duration,
    price_convertible,
    recommend_strategy,
    run_scenarios,
    sensitivity_heatmap,
)
from pricing_engine.binomial_tree import HOLD, CONVERT, CALLED, PUT


# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Convertible Bond Laboratory",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    [data-testid="stMetricValue"] {font-size: 1.5rem;}
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 0.95rem;
    }
    .recommendation-box {
        padding: 1rem 1.25rem;
        border-radius: 0.5rem;
        background: rgba(38, 39, 48, 0.05);
        border-left: 4px solid #ff6b35;
        margin: 0.5rem 0;
    }
    .small-note {color: rgba(120, 120, 120, 0.9); font-size: 0.85rem;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar — input controls
# ---------------------------------------------------------------------------

st.sidebar.markdown("## Convertible Bond Laboratory")
st.sidebar.caption("Tsiveriotis–Fernandes binomial tree pricer")

with st.sidebar.expander("📜 Bond terms", expanded=True):
    face_value = st.number_input("Face value", value=1000.0, min_value=1.0, step=10.0)
    coupon_rate = st.slider(
        "Coupon rate", 0.0, 0.15, 0.03, 0.0025, format="%.4f"
    )
    maturity = st.slider("Maturity (years)", 0.25, 15.0, 5.0, 0.25)
    coupons_per_year = st.selectbox("Coupons / year", [1, 2, 4], index=1)
    conversion_ratio = st.number_input(
        "Conversion ratio (shares per bond)",
        value=20.0,
        min_value=0.0,
        step=1.0,
    )

with st.sidebar.expander("📈 Market data", expanded=True):
    spot = st.slider("Stock price", 1.0, 500.0, 50.0, 0.5)
    volatility = st.slider("Volatility (annualised)", 0.05, 1.0, 0.30, 0.01)
    risk_free_rate = st.slider("Risk-free rate", -0.02, 0.20, 0.04, 0.0025, format="%.4f")
    credit_spread = st.slider("Credit spread", 0.0, 0.20, 0.02, 0.0025, format="%.4f")
    dividend_yield = st.slider(
        "Dividend yield", 0.0, 0.10, 0.0, 0.0025, format="%.4f"
    )

with st.sidebar.expander("🛎️ Embedded options"):
    has_call = st.checkbox("Issuer call provision", value=True)
    if has_call:
        call_from = st.slider(
            "Callable from (years)", 0.0, float(maturity), min(2.0, maturity), 0.25
        )
        call_price = st.number_input(
            "Call price", value=face_value * 1.10, min_value=0.0, step=10.0
        )
        soft_call_trigger = st.number_input(
            "Soft-call trigger (stock price; 0 = hard call)",
            value=0.0,
            min_value=0.0,
            step=1.0,
        )
        call_schedule = CallSchedule(
            callable_from=float(call_from),
            call_price=float(call_price),
            soft_call_trigger=float(soft_call_trigger),
        )
    else:
        call_schedule = None

    has_put = st.checkbox("Investor put provision", value=False)
    if has_put:
        put_date = st.slider(
            "Put date (years)", 0.25, float(maturity), min(3.0, maturity), 0.25
        )
        put_price = st.number_input(
            "Put price", value=face_value * 1.0, min_value=0.0, step=10.0
        )
        put_schedule = PutSchedule(put_dates=(float(put_date),), put_price=float(put_price))
    else:
        put_schedule = None

with st.sidebar.expander("⚙️ Numerical settings"):
    steps = st.slider("Tree steps", 50, 1500, 500, 50)
    market_price = st.number_input(
        "Market price (optional, for rich/cheap)", value=0.0, min_value=0.0, step=10.0
    )
    market_price = market_price if market_price > 0 else None

# ---------------------------------------------------------------------------
# Build the bond and run the core pricing
# ---------------------------------------------------------------------------

terms = BondTerms(
    face_value=float(face_value),
    coupon_rate=float(coupon_rate),
    maturity=float(maturity),
    coupons_per_year=int(coupons_per_year),
)
cb = ConvertibleBond(
    bond_terms=terms,
    conversion_ratio=float(conversion_ratio),
    call=call_schedule,
    put=put_schedule,
)


@st.cache_data(show_spinner=False)
def _price(_cb_args, _spot, _vol, _r, _cs, _q, _steps, _return_grids):
    """
    Cached pricing call. We tuple-ify the CB description to make it
    hashable for Streamlit's cache.
    """
    cb_local, return_grids = _rebuild_cb(_cb_args), _return_grids
    return price_convertible(
        cb_local,
        spot=_spot,
        volatility=_vol,
        risk_free_rate=_r,
        credit_spread=_cs,
        dividend_yield=_q,
        steps=_steps,
        return_grids=return_grids,
    )


def _cb_to_args(cb_obj: ConvertibleBond):
    """Convert a CB to a hashable tuple description (for caching)."""
    bt = cb_obj.bond_terms
    call = cb_obj.call
    put = cb_obj.put
    return (
        bt.face_value, bt.coupon_rate, bt.maturity, bt.coupons_per_year,
        cb_obj.conversion_ratio,
        (call.callable_from, call.call_price, call.soft_call_trigger) if call else None,
        (tuple(put.put_dates), put.put_price) if put else None,
    )


def _rebuild_cb(args) -> ConvertibleBond:
    fv, c, T, cpy, cr, call_t, put_t = args
    bt = BondTerms(face_value=fv, coupon_rate=c, maturity=T, coupons_per_year=cpy)
    call = CallSchedule(*call_t) if call_t is not None else None
    put = PutSchedule(*put_t) if put_t is not None else None
    return ConvertibleBond(bond_terms=bt, conversion_ratio=cr, call=call, put=put)


cb_args = _cb_to_args(cb)

with st.spinner("Pricing on lattice…"):
    result = _price(
        cb_args, spot, volatility, risk_free_rate, credit_spread,
        dividend_yield, steps, True,
    )

bf = bond_floor(terms, risk_free_rate, credit_spread)
parity = spot * conversion_ratio


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("Convertible Bond Laboratory")
st.caption(
    "Binomial-tree pricer with credit-aware Tsiveriotis–Fernandes split, "
    "Greeks, conversion-probability analysis, and scenario simulation."
)

# Top-row metrics
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Fair Value", f"{result.fair_value:,.2f}")
c2.metric("Bond Floor", f"{bf:,.2f}")
c3.metric("Parity", f"{parity:,.2f}")
c4.metric(
    "Option Value",
    f"{result.option_value:,.2f}",
    delta=f"{result.option_value / bf * 100:+.1f}% of floor" if bf > 0 else None,
)
c5.metric(
    "Conv. Premium",
    f"{(cb.conversion_price / spot - 1) * 100:+.1f}%"
    if spot > 0 and conversion_ratio > 0
    else "—",
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_overview, tab_greeks, tab_charts, tab_scenarios, tab_heatmap, tab_strategy = st.tabs(
    [
        "📊 Overview",
        "🔢 Greeks",
        "📉 Sensitivity charts",
        "🎯 Scenarios & P&L",
        "🌡️ Heatmap",
        "🧠 Strategy",
    ]
)


# --- Overview tab ----------------------------------------------------------
with tab_overview:
    left, right = st.columns([1.2, 1])

    with left:
        st.subheader("Decomposition")
        comp_df = pd.DataFrame({
            "Component": ["Bond floor", "Embedded option (net)", "Fair value"],
            "Value": [bf, result.option_value, result.fair_value],
        })
        fig_comp = go.Figure(go.Bar(
            x=comp_df["Component"],
            y=comp_df["Value"],
            text=[f"{v:,.2f}" for v in comp_df["Value"]],
            textposition="outside",
            marker_color=["#3b6df0", "#ff6b35", "#2ca02c"],
        ))
        fig_comp.update_layout(
            height=320, margin=dict(l=10, r=10, t=10, b=10),
            yaxis_title="Value", showlegend=False,
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        # Conversion probability donut
        st.subheader("Risk-neutral path probabilities")
        probs = conversion_probability(
            cb, spot, volatility, risk_free_rate,
            credit_spread, dividend_yield, steps=min(steps, 400),
        )
        prob_df = pd.DataFrame({
            "Outcome": ["Convert", "Called for cash", "Put", "Held to maturity"],
            "Probability": [
                probs["prob_convert"], probs["prob_called"],
                probs["prob_put"], probs["prob_redeem"],
            ],
        })
        fig_prob = go.Figure(go.Pie(
            labels=prob_df["Outcome"],
            values=prob_df["Probability"],
            hole=0.55,
            marker_colors=["#2ca02c", "#d62728", "#9467bd", "#7f7f7f"],
        ))
        fig_prob.update_layout(
            height=300, margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_prob, use_container_width=True)

    with right:
        st.subheader("Bond / convertible diagnostics")
        diag = {
            "Conversion price": f"{cb.conversion_price:,.2f}",
            "Conversion ratio": f"{conversion_ratio:.4f}",
            "Parity / Bond floor": f"{(parity / bf):.3f}" if bf > 0 else "—",
            "Macaulay duration (yrs)": f"{macaulay_duration(terms, risk_free_rate, credit_spread):.3f}",
            "YTM (cont. comp., from bond floor)": f"{(risk_free_rate + credit_spread) * 100:.3f}%",
            "Total credit-adjusted yield": f"{(risk_free_rate + credit_spread) * 100:.3f}%",
        }
        st.dataframe(
            pd.DataFrame.from_dict(diag, orient="index", columns=["Value"]),
            use_container_width=True,
        )

        if call_schedule is not None:
            st.markdown("**Call provision**")
            st.write(
                f"- Callable from year **{call_schedule.callable_from}**\n"
                f"- Call price: **{call_schedule.call_price:,.2f}**\n"
                f"- Soft-call trigger: "
                f"**{call_schedule.soft_call_trigger:,.2f}** "
                f"({'hard call' if call_schedule.soft_call_trigger == 0 else 'soft call'})"
            )
        if put_schedule is not None:
            st.markdown("**Put provision**")
            st.write(
                f"- Put date(s): **{put_schedule.put_dates}**\n"
                f"- Put price: **{put_schedule.put_price:,.2f}**"
            )


# --- Greeks tab ------------------------------------------------------------
with tab_greeks:
    st.subheader("Greeks (finite-difference)")
    with st.spinner("Computing Greeks…"):
        g = compute_greeks(
            cb, spot, volatility, risk_free_rate, credit_spread,
            dividend_yield, steps=min(steps, 400),
        )

    g1, g2, g3, g4, g5 = st.columns(5)
    g1.metric("Delta (∂V/∂S)", f"{g.delta:.4f}")
    g2.metric("Gamma (∂²V/∂S²)", f"{g.gamma:.6f}")
    g3.metric("Vega (per 1 vol pt)", f"{g.vega_1pct:.3f}")
    g4.metric("Theta (per day)", f"{g.theta_per_day:.3f}")
    g5.metric("Rho (per 1bp)", f"{g.rho_1bp:.4f}")

    st.markdown(
        """
        **Reading the Greeks**

        - **Delta** is in units of *price change per $1 of stock move*.
          Divide by the conversion ratio to get the equity-like delta
          (≤1) for hedging.
        - **Gamma** measures curvature — long-CB / short-stock arb books
          want positive gamma, which the convertible naturally has.
        - **Vega** is the long-volatility exposure: the embedded
          conversion option is long vol, so a fall in implied vol hurts.
        - **Theta** is daily time-decay: the option leg loses value as
          maturity approaches; the coupon partially offsets this.
        - **Rho** captures interest-rate sensitivity of the bond floor.
        """
    )

    # Equity-equivalent delta (per share)
    eq_delta = g.delta / conversion_ratio if conversion_ratio > 0 else float("nan")
    st.info(
        f"**Hedge ratio** — to delta-hedge a long position of 1 CB, "
        f"sell **{g.delta:.3f}** shares of stock "
        f"(equity-equivalent delta = {eq_delta:.3f})."
    )


# --- Charts tab ------------------------------------------------------------
with tab_charts:
    st.subheader("Convertible value vs stock price")

    spot_axis = np.linspace(max(spot * 0.2, 1.0), spot * 2.5, 40)
    cb_curve, parity_curve, floor_curve = [], [], []
    for S in spot_axis:
        r = price_convertible(
            cb, float(S), volatility, risk_free_rate, credit_spread,
            dividend_yield, steps=min(steps, 250),
        )
        cb_curve.append(r.fair_value)
        parity_curve.append(float(S) * conversion_ratio)
        floor_curve.append(bf)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=spot_axis, y=cb_curve, name="Convertible fair value",
        mode="lines", line=dict(color="#3b6df0", width=3),
    ))
    fig.add_trace(go.Scatter(
        x=spot_axis, y=parity_curve, name="Parity (= S × CR)",
        mode="lines", line=dict(color="#2ca02c", dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=spot_axis, y=floor_curve, name="Bond floor",
        mode="lines", line=dict(color="#7f7f7f", dash="dot"),
    ))
    fig.add_vline(x=spot, line_dash="dot", line_color="#ff6b35")
    fig.add_annotation(x=spot, y=max(cb_curve), text="Current spot",
                       showarrow=False, yshift=15, xshift=2)
    fig.update_layout(
        height=420, margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Stock price", yaxis_title="Value",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Conversion-decision boundary")
    if result.decision_grid is not None and result.stock_grid is not None:
        # Build a list of (time, stock_price, decision) for plotting
        decisions = result.decision_grid
        S_grid = result.stock_grid
        times = result.times
        n = decisions.shape[0]

        rows = []
        decision_label = {HOLD: "Hold", CONVERT: "Convert",
                          CALLED: "Called", PUT: "Put"}
        for i in range(n):
            for j in range(i + 1):
                rows.append({
                    "time": float(times[i]),
                    "stock": float(S_grid[i, j]),
                    "decision": decision_label[int(decisions[i, j])],
                })
        df_dec = pd.DataFrame(rows)

        # Limit visual stock range so chart is readable
        df_dec = df_dec[df_dec["stock"] <= spot * 5.0]

        color_map = {
            "Hold": "#7f7f7f",
            "Convert": "#2ca02c",
            "Called": "#d62728",
            "Put": "#9467bd",
        }
        fig_dec = px.scatter(
            df_dec, x="time", y="stock", color="decision",
            color_discrete_map=color_map,
            opacity=0.7,
            title=None,
        )
        fig_dec.update_traces(marker=dict(size=4))
        fig_dec.update_layout(
            height=420, margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="Time (years)", yaxis_title="Stock price",
        )
        st.plotly_chart(fig_dec, use_container_width=True)
        st.caption(
            "Each dot is a node in the binomial tree. The decision shown "
            "is the optimal action at that node under the model."
        )


# --- Scenarios tab ---------------------------------------------------------
with tab_scenarios:
    st.subheader("Pre-defined scenarios — instantaneous P&L")
    with st.spinner("Running scenarios…"):
        sc = run_scenarios(
            cb, spot, volatility, risk_free_rate, credit_spread,
            dividend_yield, steps=min(steps, 300),
        )
    sc_df = pd.DataFrame([
        {
            "Scenario": s.name,
            "Description": s.description,
            "Base price": s.base_price,
            "Scenario price": s.scenario_price,
            "P&L": s.pnl,
            "P&L %": s.pnl_pct,
        }
        for s in sc
    ])
    st.dataframe(
        sc_df.style.format({
            "Base price": "{:,.2f}", "Scenario price": "{:,.2f}",
            "P&L": "{:+,.2f}", "P&L %": "{:+.2f}%",
        }).background_gradient(subset=["P&L"], cmap="RdYlGn"),
        use_container_width=True,
    )

    fig_pnl = go.Figure(go.Bar(
        x=sc_df["Scenario"],
        y=sc_df["P&L"],
        marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in sc_df["P&L"]],
        text=[f"{v:+,.2f}" for v in sc_df["P&L"]],
        textposition="outside",
    ))
    fig_pnl.update_layout(
        height=380, margin=dict(l=10, r=10, t=10, b=80),
        yaxis_title="P&L (per bond)",
        xaxis_tickangle=-25,
    )
    st.plotly_chart(fig_pnl, use_container_width=True)


# --- Heatmap tab -----------------------------------------------------------
with tab_heatmap:
    st.subheader("Sensitivity heatmap (spot × volatility)")
    grid_size = st.slider("Grid resolution", 5, 21, 11, 2, key="heatmap_grid")
    with st.spinner(f"Building {grid_size}×{grid_size} heatmap…"):
        spots, vols, Z = sensitivity_heatmap(
            cb, spot, volatility, risk_free_rate, credit_spread,
            dividend_yield,
            grid_size=grid_size,
            steps=min(steps, 200),
        )

    fig_hm = go.Figure(data=go.Heatmap(
        x=spots, y=vols * 100.0, z=Z,
        colorscale="Viridis",
        colorbar=dict(title="Fair value"),
        hovertemplate=(
            "Spot: %{x:.2f}<br>"
            "Vol: %{y:.1f}%<br>"
            "Value: %{z:,.2f}<extra></extra>"
        ),
    ))
    fig_hm.add_trace(go.Scatter(
        x=[spot], y=[volatility * 100.0],
        mode="markers", marker=dict(size=12, color="#ff6b35", symbol="x"),
        name="Current state",
        showlegend=True,
    ))
    fig_hm.update_layout(
        height=460, margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Stock price", yaxis_title="Volatility (%)",
    )
    st.plotly_chart(fig_hm, use_container_width=True)


# --- Strategy tab ----------------------------------------------------------
with tab_strategy:
    st.subheader("Model recommendation")
    with st.spinner("Building recommendation…"):
        rec = recommend_strategy(
            cb, spot, volatility, risk_free_rate, credit_spread,
            dividend_yield, market_price=market_price, steps=min(steps, 300),
        )

    st.markdown(
        f"""
        <div class="recommendation-box">
            <h3 style="margin: 0;">{rec['action']}</h3>
            <p style="margin-top: 0.5rem;">{rec['rationale']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if rec.get("rich_cheap"):
        st.info(rec["rich_cheap"])

    st.subheader("Risk-neutral outcome probabilities")
    probs = rec["probabilities"]
    pp1, pp2, pp3, pp4 = st.columns(4)
    pp1.metric("Convert", f"{probs['prob_convert']:.1%}")
    pp2.metric("Called for cash", f"{probs['prob_called']:.1%}")
    pp3.metric("Put", f"{probs['prob_put']:.1%}")
    pp4.metric("Held to maturity", f"{probs['prob_redeem']:.1%}")

    st.markdown(
        """
        <p class="small-note">
        Recommendation logic uses theoretical fair value, parity, bond
        floor, and risk-neutral conversion probability. It is a teaching
        / decision-support output and should be combined with a view on
        credit, liquidity, and market technicals. Probabilities are
        risk-neutral and not real-world frequencies.
        </p>
        """,
        unsafe_allow_html=True,
    )


# Footer
st.markdown("---")
st.caption(
    "Convertible Bond Laboratory · Tsiveriotis–Fernandes binomial tree · "
    "Built with NumPy, Plotly, and Streamlit."
)
