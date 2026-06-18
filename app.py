import streamlit as st
import pandas as pd
import numpy as np
import sympy as sp
from preprocess import load_and_split
from baseline_models import run_baselines
from symbolic import run_pysr
from interpretability import compute_term_contributions, contributions_to_percent
from visualize import (
    plot_scatter_truth_pred,
    plot_line_truth_pred,
    plot_residual,
    plot_pie_interpretability,
)
import matplotlib.pyplot as plt
import os

# Page config & dark CSS
st.set_page_config(page_title="MathMind (Dark)", layout="wide")
st.markdown(
    """
    <style>
    .reportview-container, .main {
        background-color: #0E1117;
        color: white;
    }
    .stButton>button {
        background-color: #1f6feb;
        color: white;
    }
    .css-18e3th9 { background-color: #0E1117; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📘 MathMind — Explainable Symbolic Regression")
st.write("Upload dataset, run symbolic regression (PySR), and see interpretable pie-chart of equation terms.")

# Sidebar: upload / sample / files
st.sidebar.header("Controls")
uploaded = st.sidebar.file_uploader("Upload CSV (features...target last col)", type=["csv"])
use_sample = st.sidebar.button("Use sample synthetic dataset")
niterations = st.sidebar.slider("PySR iterations", 5, 60, 20)
run_pysr_btn = st.sidebar.button("Run PySR")
run_baselines_btn = st.sidebar.button("Run Baselines")

# Assets (optional)
if os.path.exists("assets"):
    if os.path.exists(os.path.join("assets","major_project_1.pptx")):
        st.sidebar.download_button("Download PPT", os.path.join("assets","major_project_1.pptx"))
    if os.path.exists(os.path.join("assets","screen_recording.mp4")):
        st.sidebar.video(os.path.join("assets","screen_recording.mp4"))

# Load data
if use_sample:
    X = 2 * np.random.randn(200, 5)
    y = 2.5382 * np.cos(X[:, 3]) + X[:, 0] ** 2 - 0.5
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
    df["target"] = y
    df.to_csv("sample_data.csv", index=False)
    st.success("Sample dataset created.")
    X_train, X_test, y_train, y_test = load_and_split("sample_data.csv")
elif uploaded:
    with open("uploaded.csv", "wb") as f:
        f.write(uploaded.getbuffer())
    df_temp = pd.read_csv("uploaded.csv")
    st.subheader("🗂 Uploaded Data (first rows)")
    st.dataframe(df_temp.head())
    X_train, X_test, y_train, y_test = load_and_split("uploaded.csv")
else:
    st.info("Upload a CSV or click 'Use sample synthetic dataset' in the sidebar to start.")
    st.stop()

# Baseline models
if run_baselines_btn:
    with st.spinner("Training baseline models..."):
        base_results = run_baselines(X_train, X_test, y_train, y_test)
    st.header("⚡ Baseline Model Results")
    cols = st.columns(len(base_results))
    for i, (name, res) in enumerate(base_results.items()):
        c = cols[i]
        c.metric(label=name, value=f"MSE: {res['mse']:.4f}")
        # small plot
        fig = plot_line_truth_pred(y_test.values, res["preds"])
        c.pyplot(fig)

# Run PySR
model = None
if run_pysr_btn:
    with st.spinner("Running PySR (this may take time)..."):
        model = run_pysr(X_train, y_train, niterations=niterations, progress=False)
    st.success("PySR finished!")

if model is not None:
    # Display equations table
    st.header("📄 Discovered Equations (top rows)")
    try:
        st.dataframe(model.equations_.head(10))
    except Exception:
        st.write("Equations table not available.")

    # Best equation as string
    best_str = model.get_best()["equation"]
    st.subheader("🥇 Best Equation")
    try:
        # display LaTeX
        expr = sp.sympify(best_str)
        st.latex(sp.latex(expr))
    except Exception:
        st.code(best_str)

    # Predictions
    y_pred = model.predict(np.array(X_test))
    st.subheader("📈 Predictions vs True (Test set)")
    c1, c2 = st.columns([2,1])
    with c1:
        st.pyplot(plot_scatter_truth_pred(y_test.values, y_pred))
        st.pyplot(plot_line_truth_pred(y_test.values, y_pred))
        st.pyplot(plot_residual(y_test.values, y_pred))

    # Interpretability pie-chart: average contribution across dataset
    st.subheader("🔬 Interpretability — Term Contributions (average abs over test set)")
    try:
        sym_expr = sp.sympify(best_str)
        from interpretability import compute_term_contributions, contributions_to_percent
        contributions = compute_term_contributions(sym_expr, X_test.reset_index(drop=True))
        percent_list = contributions_to_percent(contributions)
        labels = [p[0] for p in percent_list]
        percents = [p[1] for p in percent_list]
        # show table of contributions
        table_df = pd.DataFrame([(p[0], p[2], p[1]) for p in percent_list],
                                columns=["term","mean_abs_value","percent"])
        st.dataframe(table_df.style.format({"mean_abs_value":"{:.4f}","percent":"{:.2f}%"}))
        # pie chart
        fig_pie = plot_pie_interpretability(labels, percents)
        st.plotly_chart(fig_pie, use_container_width=True)
    except Exception as e:
        st.write("Could not compute interpretability: ", e)

# Allow re-run model if nothing selected
if model is None:
    st.caption("Run PySR to discover equations and see interpretability visualization.")
