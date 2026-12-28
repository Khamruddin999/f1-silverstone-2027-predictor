#for interactive ML model in streamlit application
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="2027 Silverstone F1 GP Predictor", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("data/f1_processed.csv")

@st.cache_resource
def load_model():
    return joblib.load("models/silverstone_xgb.pkl")

df = load_data()
model = load_model()

st.title("🏎️ 2027 British Grand Prix (Silverstone) Predictor")
st.markdown("Machine learning win-probability model built with **Jolpica F1 Data**, **XGBoost**, and **Plotly**.")

# Build latest 2027 baseline grid using most recent season drivers
latest_season = df["season"].max()
latest_drivers = (
    df[df["season"] == latest_season]
    .sort_values("round")
    .groupby("driver_id")
    .tail(1)[["driver_id", "driver_name", "driver_code", "constructor_name","driver_avg_finish", "team_avg_finish", "silverstone_avg_finish"]]
    .reset_index(drop=True)
)

# Sidebar simulation controls
st.sidebar.header("2027 Grid Simulation")
st.sidebar.write("Adjust expected starting grid positions for key contenders:")

simulated_grid = {}
for i, row in latest_drivers.iterrows():
    default_pos = min(i + 1, 20)
    simulated_grid[row["driver_id"]] = st.sidebar.slider(
        f"{row['driver_name']} ({row['constructor_name']})",
        min_value=1, max_value=20, value=default_pos, key=row["driver_id"]
    )

latest_drivers["grid"] = latest_drivers["driver_id"].map(simulated_grid)

# Predict Win Probabilities
features = ["grid", "driver_avg_finish", "team_avg_finish", "silverstone_avg_finish"]
raw_probs = model.predict_proba(latest_drivers[features])[:, 1]

# Normalize so probabilities sum to 100%
latest_drivers["win_prob"] = (raw_probs / raw_probs.sum()) * 100
latest_drivers = latest_drivers.sort_values("win_prob", ascending=False).reset_index(drop=True)

# Top KPI
winner = latest_drivers.iloc[0]
col1, col2, col3 = st.columns(3)
col1.metric("Predicted 2027 Winner", winner["driver_name"], winner["constructor_name"])
col2.metric("Win Probability", f"{winner['win_prob']:.1f}%")
col3.metric("Simulated Grid Position", f"P{int(winner['grid'])}")

# Tabs for Predictions & Racer Profiles
tab1, tab2 = st.tabs(["📊 Win Probability Forecast", "🧑‍🚀 Racer Profiles & Silverstone History"])

with tab1:
    st.subheader("Predicted 2027 Silverstone Win Probabilities (%)")
    fig_bar = px.bar(
        latest_drivers.head(10),
        x="win_prob",
        y="driver_name",
        orientation="h",
        color="constructor_name",
        text=latest_drivers.head(10)["win_prob"].apply(lambda x: f"{x:.1f}%"),
        labels={"win_prob": "Win Probability (%)", "driver_name": "Driver", "constructor_name": "Team"},
        height=450
    )
    fig_bar.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Simulated Grid vs. Win Probability")
    fig_scatter = px.scatter(
        latest_drivers,
        x="grid",
        y="win_prob",
        color="constructor_name",
        hover_name="driver_name",
        size="win_prob",
        labels={"grid": "Starting Grid Position", "win_prob": "Win Probability (%)"},
    )
    fig_scatter.update_xaxes(autorange="reversed")
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab2:
    st.subheader("Interactive Driver Profile")
    selected_driver_name = st.selectbox("Select a Driver", latest_drivers["driver_name"].tolist())
    driver_df = df[df["driver_name"] == selected_driver_name]
    silver_df = driver_df[driver_df["circuit_id"] == "silverstone"]

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Dataset Races", len(driver_df))
    p2.metric("Dataset Wins", int((driver_df["position"] == 1).sum()))
    p3.metric("Total Points", f"{driver_df['points'].sum():.0f}")
    p4.metric(
        "Silverstone Avg Finish",
        f"P{silver_df['position'].mean():.1f}" if len(silver_df) > 0 else "N/A"
    )

    st.write(f"#### {selected_driver_name} — Historical Results at Silverstone")
    if len(silver_df) > 0:
        fig_hist = px.line(
            silver_df,
            x="season",
            y="position",
            markers=True,
            labels={"season": "Season", "position": "Finishing Position"},
        )
        fig_hist.update_yaxes(autorange="reversed", dtick=2)
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.info("No previous Silverstone results found in this dataset for the selected driver.")