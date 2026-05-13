import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
INDICATORS_EMPOWERMENT = [
    "122. Women having a bank or savings account that they themselves use (%)",
    "123. Women having a mobile phone that they themselves use (%)",
    "119. Currently married women who usually participate in three household decisions25 (%)",
    "16. Women with 10 or more years of schooling (%)",
    "120. Women who worked in the last 12 months and were paid in cash (%)",
]

INDICATOR_STUNTING = "81. Children under 5 years who are stunted (height-for-age)18 (%)"
SHORT_NAMES = {
    "122. Women having a bank or savings account that they themselves use (%)": "Bank Account",
    "123. Women having a mobile phone that they themselves use (%)": "Mobile Phone",
    "119. Currently married women who usually participate in three household decisions25 (%)": "Household Decisions",
    "16. Women with 10 or more years of schooling (%)": "Education 10+",
    "120. Women who worked in the last 12 months and were paid in cash (%)": "Paid Work",
}
@st.cache_data
def load_data():
    df = pd.read_csv("data/NFHS-5-States fact sheet.csv")
    
    exclude = [
        "India",
        "Andaman & Nicobar Islands",
        "Chandigarh",
        "Dadra & Nagar Haveli and Daman & Diu",
        "Lakshadweep",
        "Ladakh",
        "NCT Delhi",
        "Puducherry",
        "Jammu & Kashmir",
    ]
    
    df = df[~df["state"].isin(exclude)]
    return df
def get_wide_format(df):
    all_indicators = INDICATORS_EMPOWERMENT + [INDICATOR_STUNTING]
    df_filtered = df[df["indicator"].isin(all_indicators)]
    
    df_wide = df_filtered.pivot_table(
        index="state",
        columns="indicator",
        values=["nfhs4_total", "nfhs5_total"]
    )
    
    df_wide.columns = [f"{val}_{ind}" for val, ind in df_wide.columns]
    df_wide = df_wide.reset_index()
    
    return df_wide
def compute_deltas(df_wide):
    for ind in INDICATORS_EMPOWERMENT:
        short = SHORT_NAMES[ind]
        df_wide[f"delta_{short}"] = (
            df_wide[f"nfhs5_total_{ind}"] - df_wide[f"nfhs4_total_{ind}"]
        )
    
    df_wide["delta_stunting"] = (
        df_wide[f"nfhs4_total_{INDICATOR_STUNTING}"] - 
        df_wide[f"nfhs5_total_{INDICATOR_STUNTING}"]
    )
    
    df_wide["total_momentum"] = df_wide[
        [f"delta_{SHORT_NAMES[ind]}" for ind in INDICATORS_EMPOWERMENT]
    ].mean(axis=1)
    
    return df_wide
def run_clustering(df_wide, n_clusters):
    delta_cols = [f"delta_{SHORT_NAMES[ind]}" for ind in INDICATORS_EMPOWERMENT]
    
    X = df_wide[delta_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    df_wide["cluster"] = kmeans.fit_predict(X_scaled)
    
    sil_score = silhouette_score(X_scaled, df_wide["cluster"])
    
    momentum_by_cluster = df_wide.groupby("cluster")["total_momentum"].mean()
    tier_names = ["Rapid Accelerators", "Steady Gainers", "Slow Movers", "Stagnant", "Very Stagnant"]
    name_map = {
        cluster_id: tier_names[rank]
        for rank, cluster_id in enumerate(
            momentum_by_cluster.sort_values(ascending=False).index
        )
    }
    df_wide["cluster_label"] = df_wide["cluster"].map(name_map)
    
    return df_wide, sil_score
# ── APP STARTS HERE ──

st.set_page_config(
    page_title="The Momentum of Agency",
    page_icon="🗺️",
    layout="wide"
)

st.title("🗺️ The Momentum of Agency")
st.markdown("#### Tracking the *velocity* of women's socio-economic empowerment across Indian states")
st.markdown("States are grouped not by **where they are** but by **how fast they are moving** — NFHS-4 (2015–16) → NFHS-5 (2019–21)")
st.divider()
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    n_clusters = st.slider(
        "Number of clusters (k)",
        min_value=3,
        max_value=5,
        value=4
    )
    st.markdown("---")
    st.caption(
        "Data: NFHS-4 (2015–16) & NFHS-5 (2019–21). "
        "Clustering is performed on change scores, not absolute values."
    )
df_raw = load_data()
df_wide = get_wide_format(df_raw)
df_wide = compute_deltas(df_wide)
df_wide, sil_score = run_clustering(df_wide, n_clusters=n_clusters)
tab1, tab2, tab3 = st.tabs([
    "📊 Momentum Clusters",
    "🔍 State Explorer", 
    "🔗 The Health Bridge",
])
with tab1:
    st.markdown("### Which states are accelerating — and which are stagnating?")
    
    CLUSTER_COLORS = {
    "Rapid Accelerators": "#2ecc71",
    "Steady Gainers": "#3498db",
    "Slow Movers": "#f39c12",
    "Stagnant": "#e74c3c",
    "Very Stagnant": "#8e44ad",
}
    
    df_sorted = df_wide.sort_values("total_momentum", ascending=True).reset_index(drop=True)
    
    fig = px.bar(
        df_sorted,
        x="total_momentum",
        y="state",
        color="cluster_label",
        color_discrete_map=CLUSTER_COLORS,
        orientation="h",
        labels={
            "total_momentum": "Average Change Score (percentage points)",
            "state": "",
            "cluster_label": "Momentum Tier"
        },
        title="Empowerment Momentum by State"
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    fig.update_layout(height=700)
    st.plotly_chart(fig, use_container_width=True)
with tab2:
    st.markdown("### Deep dive into any state")
    
    selected_state = st.selectbox("Select a state", sorted(df_wide["state"].tolist()))
    
    row = df_wide[df_wide["state"] == selected_state].iloc[0]
    
    tier = row["cluster_label"]
    tier_color = CLUSTER_COLORS[tier]
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Momentum Tier", tier)
    col2.metric("Overall Momentum Score", f"{row['total_momentum']:.1f} pp")
    col3.metric("Stunting Reduction", f"{row['delta_stunting']:.1f} pp")
    
    st.markdown("---")
    
    state_deltas = {
        SHORT_NAMES[ind]: row[f"delta_{SHORT_NAMES[ind]}"]
        for ind in INDICATORS_EMPOWERMENT
    }
    
    df_state = pd.DataFrame({
        "Indicator": list(state_deltas.keys()),
        "Change (pp)": list(state_deltas.values())
    }).sort_values("Change (pp)", ascending=True)
    
    fig2 = px.bar(
        df_state,
        x="Change (pp)",
        y="Indicator",
        orientation="h",
        color="Change (pp)",
        color_continuous_scale=["#e74c3c", "#f39c12", "#2ecc71"],
        title=f"{selected_state}: Change in each indicator (NFHS-4 → NFHS-5)"
    )
    fig2.update_layout(height=350, coloraxis_showscale=False)
    st.plotly_chart(fig2, use_container_width=True)
with tab3:
    st.markdown("### Does empowerment momentum predict child health improvement?")
    st.markdown("Each dot is a state. X-axis is empowerment velocity. Y-axis is stunting reduction. A positive correlation supports the hypothesis.")
    
    fig3 = px.scatter(
        df_wide,
        x="total_momentum",
        y="delta_stunting",
        color="cluster_label",
        color_discrete_map=CLUSTER_COLORS,
        hover_name="state",
        trendline="ols",
        trendline_scope="overall",
        labels={
            "total_momentum": "Empowerment Momentum (avg change in pp)",
            "delta_stunting": "Stunting Reduction (pp)",
            "cluster_label": "Momentum Tier"
        },
        title="Empowerment Momentum vs Child Stunting Reduction across Indian States"
    )
    fig3.update_traces(marker=dict(size=10, opacity=0.8))
    fig3.update_layout(height=500)
    st.plotly_chart(fig3, use_container_width=True)