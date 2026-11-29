import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from xgboost import XGBRegressor

st.set_page_config(
    page_title="Lanka Weather AI",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_URL = "https://raw.githubusercontent.com/dhananjaya-hbc/lanka-data-tracker/main/data/weather.csv"
BUNDLE_PATH = "models_bundle.pkl"

RELEASE_TAG = os.getenv("MODEL_RELEASE_TAG", "v1.0.0")
REPO_OWNER = os.getenv("GITHUB_REPO_OWNER", "Senthalan-SKS")
REPO_NAME = os.getenv("GITHUB_REPO_NAME", "ml-proj")

MODEL_DOWNLOAD_URLS = {
    "models_bundle.pkl": f"https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/download/{RELEASE_TAG}/models_bundle.pkl",
    "stacking_components.pkl": f"https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/download/{RELEASE_TAG}/stacking_components.pkl",
}

def ensure_model_files():
    """Ensure all required model files exist locally; automatically download any missing from GitHub Release."""
    import urllib.request

    for filename, url in MODEL_DOWNLOAD_URLS.items():
        if not os.path.exists(filename):
            size_hint = "430" if "bundle" in filename else "68"
            st.info(f"Downloading required model file `{filename}` (~{size_hint} MB)... This only runs once on initial setup.")
            progress_bar = st.progress(0, text=f"Downloading {filename}...")
            tmp_filename = filename + ".tmp"

            def reporthook(block_num, block_size, total_size):
                if total_size > 0:
                    percent = min(int(block_num * block_size * 100 / total_size), 100)
                    downloaded_mb = (block_num * block_size) / (1024 * 1024)
                    total_mb = total_size / (1024 * 1024)
                    progress_bar.progress(percent, text=f"Downloading {filename} ({percent}% - {downloaded_mb:.1f} / {total_mb:.1f} MB)...")

            try:
                urllib.request.urlretrieve(url, tmp_filename, reporthook)
                if os.path.exists(filename):
                    os.remove(filename)
                os.rename(tmp_filename, filename)
                progress_bar.empty()
                st.success(f"`{filename}` downloaded successfully!")
            except Exception as exc:
                progress_bar.empty()
                if os.path.exists(tmp_filename):
                    try:
                        os.remove(tmp_filename)
                    except Exception:
                        pass
                st.error(
                    f"Unable to automatically download `{filename}` from release `{RELEASE_TAG}`: {exc}.\n\n"
                    f"Please make sure the release tag `{RELEASE_TAG}` exists at: "
                    f"https://github.com/{REPO_OWNER}/{REPO_NAME}/releases and includes `{filename}` as an attached binary asset."
                )
                st.stop()

MODEL_INFO = {
    "Persistence": {
        "family": "Baseline",
        "description": "Assumes tomorrow's maximum temperature will be the same as today's. A simple reference point for judging whether ML models add value.",
    },
    "Linear Regression": {
        "family": "Linear baseline",
        "description": "Fits a linear relationship between the engineered weather features and tomorrow's maximum temperature. Useful as an interpretable baseline.",
    },
    "Decision Tree": {
        "family": "Tree",
        "description": "Learns a sequence of feature-based splits. It can capture non-linear patterns, but a single tree can overfit.",
    },
    "Bagging": {
        "family": "Bagging ensemble",
        "description": "Trains multiple decision trees on bootstrapped samples and averages their predictions to reduce variance.",
    },
    "Random Forest": {
        "family": "Bagging ensemble",
        "description": "A collection of decision trees trained with random feature subsets. Averaging helps improve stability and generalisation.",
    },
    "Extra Trees": {
        "family": "Bagging ensemble",
        "description": "Builds many highly randomised trees and averages them. Random split selection can reduce variance and training time.",
    },
    "AdaBoost": {
        "family": "Boosting ensemble",
        "description": "Trains weak learners sequentially, giving more attention to observations that previous learners predicted poorly.",
    },
    "Gradient Boosting": {
        "family": "Boosting ensemble",
        "description": "Builds trees sequentially, with each new tree attempting to correct errors made by the existing ensemble.",
    },
    "XGBoost": {
        "family": "Boosting ensemble",
        "description": "An optimised gradient-boosted tree implementation with regularisation and efficient training.",
    },
    "LightGBM": {
        "family": "Boosting ensemble",
        "description": "A gradient-boosted tree framework designed for efficient training using histogram-based methods and leaf-wise growth.",
    },
    "Stacking (RF+XGB+LGBM+MLP)": {
        "family": "Stacking ensemble",
        "description": "Combines Random Forest, XGBoost, LightGBM and an MLP neural network. A Ridge meta-learner learns how to combine their predictions.",
    },
}

@st.cache_data(show_spinner="Loading weather data...")
def load_data():
    source = "weather.csv" if os.path.exists("weather.csv") else DATA_URL
    frame = pd.read_csv(source, parse_dates=["date"])
    frame = frame.sort_values(["city", "date"]).reset_index(drop=True)
    return frame

@st.cache_resource(show_spinner="Loading trained models...")
def load_bundle():
    """Load sklearn models with joblib and XGBoost models in native JSON format."""
    ensure_model_files()
    required_files = [BUNDLE_PATH, "xgboost_model.json", "stack_xgboost_model.json", "stacking_components.pkl"]
    missing = [name for name in required_files if not os.path.exists(name)]
    if missing:
        raise FileNotFoundError("Missing model files: " + ", ".join(missing))

    bundle = joblib.load(BUNDLE_PATH)

    xgb_model = XGBRegressor()
    xgb_model.load_model("xgboost_model.json")
    bundle["models"]["XGBoost"] = xgb_model

    stack_xgb = XGBRegressor()
    stack_xgb.load_model("stack_xgboost_model.json")
    stack_parts = joblib.load("stacking_components.pkl")
    bundle["stacking_components"] = {
        "rf": stack_parts["rf"],
        "xgb": stack_xgb,
        "lgbm": stack_parts["lgbm"],
        "mlp": stack_parts["mlp"],
        "meta": stack_parts["meta"],
    }
    return bundle

def build_input_features(history, district, values, features, city_codes):
    """Rebuild the latest-day feature row using user-entered current weather."""
    district_history = history[history["city"] == district].sort_values("date").copy()
    if district_history.empty:
        raise ValueError(f"No historical records found for {district}.")

    latest = district_history.iloc[-1].copy()
    latest_date = pd.Timestamp(latest["date"])

    # Use user values for the current day's weather.
    for column, value in values.items():
        latest[column] = value

    # Historical lag features use observations before the selected/current day.
    previous = district_history.iloc[:-1]
    if len(previous) < 30:
        raise ValueError("At least 30 previous daily records are needed to calculate rolling features.")

    latest["tmax_lag1"] = previous["temp_max_c"].iloc[-1]
    latest["tmax_lag2"] = previous["temp_max_c"].iloc[-2]
    latest["tmax_lag3"] = previous["temp_max_c"].iloc[-3]
    latest["tmax_lag7"] = previous["temp_max_c"].iloc[-7]
    latest["tmin_lag1"] = previous["temp_min_c"].iloc[-1]

    latest["tmax_roll7"] = pd.concat([
        previous["temp_max_c"].tail(6),
        pd.Series([values["temp_max_c"]])
    ], ignore_index=True).mean()

    latest["tmax_roll30"] = pd.concat([
        previous["temp_max_c"].tail(29),
        pd.Series([values["temp_max_c"]])
    ], ignore_index=True).mean()

    latest["rain_roll7"] = pd.concat([
        previous["precipitation_mm"].tail(6),
        pd.Series([values["precipitation_mm"]])
    ], ignore_index=True).sum()

    latest["hum_roll7"] = pd.concat([
        previous["humidity_mean_pct"].tail(6),
        pd.Series([values["humidity_mean_pct"]])
    ], ignore_index=True).mean()

    day_of_year = latest_date.dayofyear
    latest["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    latest["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    latest["month"] = latest_date.month
    latest["city_code"] = city_codes[district]

    row = pd.DataFrame([{feature: latest[feature] for feature in features}])
    return row.astype(float), latest_date

def get_predictions(bundle, feature_row, current_max):
    predictions = {"Persistence": float(current_max)}
    for name, model in bundle["models"].items():
        predictions[name] = float(model.predict(feature_row)[0])

    # Recreate the StackingRegressor inference step without pickling its XGBoost Booster.
    # The meta-learner was trained on OOF predictions in this exact estimator order.
    parts = bundle["stacking_components"]
    meta_features = np.column_stack([
        parts["rf"].predict(feature_row),
        parts["xgb"].predict(feature_row),
        parts["lgbm"].predict(feature_row),
        parts["mlp"].predict(feature_row),
    ])
    predictions["Stacking (RF+XGB+LGBM+MLP)"] = float(parts["meta"].predict(meta_features)[0])
    return predictions

# -------------------- Load resources --------------------
try:
    weather = load_data()
except Exception as exc:
    st.error(f"Could not load the weather dataset: {exc}")
    st.stop()

try:
    bundle = load_bundle()
except Exception as exc:
    st.error(f"Could not load trained models: {exc}")
    st.info("Run the updated Colab export cell and place all four exported model files beside app.py.")
    st.stop()

FEATURES = bundle["features"]
CITY_CODES = bundle["city_codes"]
MODELS = bundle["models"]
metrics = pd.DataFrame(bundle.get("metrics", []))
districts = sorted(set(weather["city"].dropna()) & set(CITY_CODES.keys()))
if not districts:
    st.error("No districts in the dataset match the saved model's city-code mapping.")
    st.stop()

st.title("🌦️ Lanka Weather AI")
st.caption("Next-day maximum temperature estimates for Sri Lankan districts using baseline, bagging, boosting and stacking models.")

# -------------------- Sidebar inputs --------------------
st.sidebar.header("Forecast inputs")
district = st.sidebar.selectbox(
    "District",
    districts,
    index=districts.index("Colombo") if "Colombo" in districts else 0,
)

district_data = weather[weather["city"] == district].sort_values("date")
latest = district_data.iloc[-1]
st.sidebar.caption(f"Latest dataset date: {latest['date']:%d %b %Y}")

with st.sidebar.form("weather_inputs"):
    st.markdown("**Enter today's weather**")
    max_temp = st.number_input("Maximum temperature (°C)", value=float(latest["temp_max_c"]), step=0.1)
    min_temp = st.number_input("Minimum temperature (°C)", value=float(latest["temp_min_c"]), step=0.1)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, value=float(latest["precipitation_mm"]), step=0.5)
    wind = st.number_input("Maximum wind speed (km/h)", min_value=0.0, value=float(latest["wind_speed_max_kmh"]), step=0.5)
    humidity = st.number_input("Mean humidity (%)", min_value=0.0, max_value=100.0, value=float(latest["humidity_mean_pct"]), step=1.0)
    submitted = st.form_submit_button("Generate all predictions", type="primary", use_container_width=True)

if "forecast_values" not in st.session_state:
    st.session_state.forecast_values = {
        "temp_max_c": float(latest["temp_max_c"]),
        "temp_min_c": float(latest["temp_min_c"]),
        "precipitation_mm": float(latest["precipitation_mm"]),
        "wind_speed_max_kmh": float(latest["wind_speed_max_kmh"]),
        "humidity_mean_pct": float(latest["humidity_mean_pct"]),
    }
    st.session_state.forecast_district = district

if submitted:
    st.session_state.forecast_values = {
        "temp_max_c": max_temp,
        "temp_min_c": min_temp,
        "precipitation_mm": rainfall,
        "wind_speed_max_kmh": wind,
        "humidity_mean_pct": humidity,
    }
    st.session_state.forecast_district = district

values = st.session_state.forecast_values
active_district = st.session_state.forecast_district

if active_district != district:
    st.info("The district has changed. Submit the form to generate a forecast using the selected district's weather history.")
    st.stop()

try:
    input_row, forecast_date = build_input_features(
        weather, district, values, FEATURES, CITY_CODES
    )
    predictions = get_predictions(bundle, input_row, values["temp_max_c"])
except Exception as exc:
    st.error(f"Unable to generate predictions: {exc}")
    st.stop()

forecast_day = forecast_date + pd.Timedelta(days=1)
best_model = None
if not metrics.empty and {"Model", "RMSE"}.issubset(metrics.columns):
    candidate = metrics[~metrics["Model"].isin(["Persistence (tomorrow = today)", "Persistence"])]
    if not candidate.empty:
        best_model = candidate.sort_values("RMSE").iloc[0]["Model"]

st.subheader(f"{district} · Forecast for {forecast_day:%A, %d %B %Y}")
st.caption("All estimates use the same input values and the feature-engineering process from the training notebook.")

# -------------------- Main results --------------------
prediction_frame = pd.DataFrame(
    [{"Model": name, "Predicted maximum temperature (°C)": value}
     for name, value in predictions.items()]
).sort_values("Predicted maximum temperature (°C)", ascending=False)

best_prediction_name = None
if best_model in predictions:
    best_prediction_name = best_model
elif "Random Forest" in predictions:
    best_prediction_name = "Random Forest"

if best_prediction_name:
    a, b, c = st.columns(3)
    a.metric("Selected model estimate", f"{predictions[best_prediction_name]:.1f} °C")
    a.caption(best_prediction_name)
    b.metric("Models evaluated", len(predictions))
    c.metric("Today's maximum temperature", f"{values['temp_max_c']:.1f} °C")

tab1, tab2, tab3, tab4 = st.tabs([
    "📍 Predictions",
    "📊 Model comparison",
    "📈 Weather history",
    "ℹ️ Model information",
])

with tab1:
    left, right = st.columns([1.35, 1])
    with left:
        fig = px.bar(
            prediction_frame.sort_values("Predicted maximum temperature (°C)"),
            x="Predicted maximum temperature (°C)",
            y="Model",
            orientation="h",
            text_auto=".2f",
            title="Next-day temperature estimate by model",
        )
        fig.update_layout(height=520, yaxis_title="", xaxis_title="Temperature (°C)")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("**Prediction summary**")
        st.dataframe(
            prediction_frame.sort_values("Predicted maximum temperature (°C)", ascending=False).round(2),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("The persistence baseline simply repeats today's maximum temperature.")
    st.markdown("**Model explanations**")
    for model_name, estimate in predictions.items():
        info = MODEL_INFO.get(model_name, {
            "family": "Trained model",
            "description": "A trained estimator loaded from the notebook's model bundle.",
        })
        with st.expander(f"{model_name} · {estimate:.2f} °C"):
            st.caption(info["family"])
            st.write(info["description"])

with tab2:
    if not metrics.empty:
        st.markdown("Performance measured on the notebook's chronological hold-out test set.")
        st.dataframe(metrics.round(3), use_container_width=True, hide_index=True)
        if "RMSE" in metrics.columns:
            rmse_data = metrics.sort_values("RMSE", ascending=True)
            fig = px.bar(
                rmse_data,
                x="Model",
                y="RMSE",
                title="Test RMSE by model (lower is better)",
                text_auto=".3f",
            )
            fig.update_layout(xaxis_tickangle=-35, yaxis_title="RMSE (°C)")
            st.plotly_chart(fig, use_container_width=True)
        if "MAE" in metrics.columns:
            fig = px.bar(
                metrics.sort_values("MAE"),
                x="Model",
                y="MAE",
                title="Test MAE by model (lower is better)",
                text_auto=".3f",
            )
            fig.update_layout(xaxis_tickangle=-35, yaxis_title="MAE (°C)")
            st.plotly_chart(fig, use_container_width=True)
        if "R2" in metrics.columns:
            fig = px.bar(
                metrics.sort_values("R2", ascending=False),
                x="Model",
                y="R2",
                title="Test R² by model (higher is better)",
                text_auto=".3f",
            )
            fig.update_layout(xaxis_tickangle=-35, yaxis_title="R²")
            st.plotly_chart(fig, use_container_width=True)
        if best_model:
            st.success(f"Best model on the saved test results by RMSE: {best_model}")
    else:
        st.warning("No metrics were found in models_bundle.pkl. Re-run the export cell after model evaluation.")

with tab3:
    history = district_data.tail(60)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history["date"], y=history["temp_max_c"],
        mode="lines+markers", name="Observed maximum temperature"
    ))
    fig.add_trace(go.Scatter(
        x=[forecast_day], y=[predictions[best_prediction_name or list(predictions)[0]]],
        mode="markers", name="Forecast",
        marker=dict(size=14, symbol="star"),
    ))
    fig.update_layout(
        title=f"{district}: recent maximum temperature and forecast",
        xaxis_title="Date",
        yaxis_title="Temperature (°C)",
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.markdown("""
### What does this application do?
It estimates the next day's maximum temperature for the selected district. The models receive the same engineered weather features so their estimates can be compared fairly.

### Input features
- Today's maximum and minimum temperature
- Rainfall, maximum wind speed and mean humidity
- District location and district code
- Historical lag and rolling-window features
- Calendar features

### How to read the evaluation metrics
- **MAE:** average absolute prediction error, in °C. Lower is better.
- **RMSE:** penalises larger errors more strongly, in °C. Lower is better.
- **R²:** proportion of target variation explained by the model. Higher is generally better.

### Important limitation
These are model estimates, not official meteorological forecasts. They use the dataset's latest available observation as the forecast origin. The user-entered values replace that observation's current-day weather values; historical lag values remain based on the preceding observations.
""")
    st.markdown("### Model families")
    st.write("The dashboard includes a persistence baseline, linear regression, Decision Tree, Bagging, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, XGBoost, LightGBM and the stacking ensemble, provided those estimators were exported by the notebook.")
