"""
Day 07 — Air Quality EDA & Forecasting Dashboard (Delhi Dataset)
Theme: Data Science / Green AI
Tags: eda, forecasting, green-ai, streamlit

Demonstrates: Full EDA pipeline and time-series forecasting on air quality
data, directly referencing Man Patel's academic project on Delhi air pollution.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

st.set_page_config(page_title="Air Quality Dashboard", page_icon="🌫️", layout="wide")
st.title("🌫️ Delhi Air Quality — EDA & Forecasting")
st.markdown("Exploratory analysis and ML forecasting of PM2.5 pollution levels.")

# ── Generate synthetic Delhi-like AQI data ─────────────────────────────────────
@st.cache_data
def generate_data(n_days=730, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    # Seasonal pattern: worse in winter (Nov-Feb), better in monsoon (Jul-Sep)
    seasonal = 180 + 80 * np.cos(2 * np.pi * (np.arange(n_days) - 300) / 365)
    trend    = np.linspace(0, -20, n_days)   # slight improvement over time
    noise    = np.random.normal(0, 30, n_days)
    pm25     = np.clip(seasonal + trend + noise, 20, 500)

    temp  = 25 - 15 * np.cos(2 * np.pi * np.arange(n_days) / 365) + np.random.normal(0, 3, n_days)
    humid = 60 + 25 * np.sin(2 * np.pi * (np.arange(n_days) - 90) / 365) + np.random.normal(0, 10, n_days)
    wind  = np.clip(10 + np.random.exponential(5, n_days), 0, 40)
    rain  = np.clip(np.random.exponential(2, n_days) * (np.sin(2*np.pi*(np.arange(n_days)-150)/365) > 0.3), 0, 50)

    return pd.DataFrame({"date": dates, "PM2.5": pm25.round(1), "Temperature_C": temp.round(1),
                          "Humidity_%": humid.round(1), "Wind_kmh": wind.round(1), "Rain_mm": rain.round(1),
                          "Month": dates.month, "DayOfYear": np.arange(n_days)})

df = generate_data()
df["AQI_Category"] = pd.cut(df["PM2.5"], bins=[0,12,35,55,150,250,500],
                              labels=["Good","Moderate","USG","Unhealthy","Very Unhealthy","Hazardous"])

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Controls")
view_mode = st.sidebar.radio("View", ["EDA", "Forecasting"])
year_filter = st.sidebar.selectbox("Year", ["All", "2022", "2023"])
if year_filter != "All":
    df = df[df["date"].dt.year == int(year_filter)]

# ── EDA tab ────────────────────────────────────────────────────────────────────
if view_mode == "EDA":
    st.subheader("📊 Exploratory Data Analysis")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg PM2.5",  f"{df['PM2.5'].mean():.1f} µg/m³")
    c2.metric("Max PM2.5",  f"{df['PM2.5'].max():.1f} µg/m³")
    c3.metric("Hazardous days", int((df["AQI_Category"] == "Hazardous").sum()))
    c4.metric("Good air days", int((df["AQI_Category"] == "Good").sum()))

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("📈 PM2.5 Time Series")
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(df["date"], df["PM2.5"], color="#378ADD", alpha=0.7, linewidth=0.8)
        ax.axhline(35, color="#F0C419", linestyle="--", label="WHO guideline (35)")
        ax.axhline(150, color="#D85A30", linestyle="--", label="Unhealthy (150)")
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.legend(fontsize=8)
        plt.xticks(rotation=30)
        plt.tight_layout()
        st.pyplot(fig)

    with col_b:
        st.subheader("📅 Monthly Avg PM2.5")
        monthly = df.groupby("Month")["PM2.5"].mean()
        month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        fig2, ax2 = plt.subplots(figsize=(7, 3))
        bars = ax2.bar(month_names, monthly.values,
                       color=["#D85A30" if v > 150 else "#F0C419" if v > 55 else "#1D9E75" for v in monthly.values])
        ax2.set_ylabel("Avg PM2.5 (µg/m³)")
        plt.tight_layout()
        st.pyplot(fig2)

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("🔗 Correlation Heatmap")
        num_cols = ["PM2.5","Temperature_C","Humidity_%","Wind_kmh","Rain_mm"]
        corr = df[num_cols].corr()
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        im = ax3.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax3.set_xticks(range(len(num_cols))); ax3.set_xticklabels(num_cols, rotation=45, ha="right", fontsize=8)
        ax3.set_yticks(range(len(num_cols))); ax3.set_yticklabels(num_cols, fontsize=8)
        plt.colorbar(im, ax=ax3)
        for i in range(len(num_cols)):
            for j in range(len(num_cols)):
                ax3.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=7)
        plt.tight_layout()
        st.pyplot(fig3)

    with col_d:
        st.subheader("🏷️ AQI Category Distribution")
        cat_counts = df["AQI_Category"].value_counts()
        cat_colors = {"Good":"#1D9E75","Moderate":"#F0C419","USG":"#F0A500","Unhealthy":"#D85A30","Very Unhealthy":"#993C1D","Hazardous":"#4A1B0C"}
        fig4, ax4 = plt.subplots(figsize=(5, 4))
        colors = [cat_colors.get(c, "#888") for c in cat_counts.index]
        ax4.pie(cat_counts.values, labels=cat_counts.index, colors=colors, autopct="%1.1f%%", startangle=140)
        plt.tight_layout()
        st.pyplot(fig4)

# ── Forecasting tab ────────────────────────────────────────────────────────────
else:
    st.subheader("🔮 PM2.5 Forecasting with Random Forest")
    forecast_days = st.slider("Forecast horizon (days)", 7, 90, 30)
    features = ["DayOfYear","Month","Temperature_C","Humidity_%","Wind_kmh","Rain_mm"]
    X = df[features]; y = df["PM2.5"]
    split = int(len(df) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2  = r2_score(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5

    c1, c2 = st.columns(2)
    c1.metric("R² Score", round(r2, 3))
    c2.metric("RMSE", f"{rmse:.1f} µg/m³")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["date"].iloc[split:], y_test.values, color="#378ADD", label="Actual", alpha=0.7)
    ax.plot(df["date"].iloc[split:], y_pred,        color="#D85A30", label="Predicted", alpha=0.7)
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("🔑 Feature Importances")
    imp = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True)
    fig2, ax2 = plt.subplots(figsize=(6, 3))
    ax2.barh(imp.index, imp.values, color="#7F77DD")
    ax2.set_xlabel("Importance")
    plt.tight_layout()
    st.pyplot(fig2)
