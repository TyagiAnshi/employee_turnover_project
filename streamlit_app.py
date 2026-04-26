"""
app.py  (Streamlit frontend — port 8501)
Employee Turnover Predictor — interactive dashboard.

Tabs
────
1. Model Comparison  — bar charts for all 3 models
2. Predict Employee  — form with sliders → single prediction
3. Batch Prediction  — upload CSV → results table + download
4. Feature Importance— sorted coefficient bar chart

Run (with Flask already running on :5000):
    streamlit run frontend/app.py
"""

import io

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ── Config ───────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:5000/api"
MODEL_OPTIONS = ["Baseline", "Lasso", "Ridge"]

st.set_page_config(
    page_title="Employee Turnover Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: #1e2130;
        border: 1px solid #2d3250;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        text-align: center;
    }
    .metric-val  { font-size: 2rem; font-weight: 700; color: #7C83FD; }
    .metric-lbl  { font-size: 0.82rem; color: #9599b3; margin-top: 2px; }
    .risk-high   { color: #ff6b6b; font-weight: 700; }
    .risk-medium { color: #ffd93d; font-weight: 700; }
    .risk-low    { color: #6bcb77; font-weight: 700; }
    .prediction-box {
        border-radius: 14px;
        padding: 1.5rem;
        margin-top: 1rem;
        text-align: center;
    }
    .pred-leave { background: #2a1a1a; border: 2px solid #ff6b6b; }
    .pred-stay  { background: #1a2a1a; border: 2px solid #6bcb77; }
    .pred-title { font-size: 1.6rem; font-weight: 800; margin-bottom: 0.3rem; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def fetch_metrics():
    r = requests.get(f"{API_BASE}/models/metrics", timeout=5)
    r.raise_for_status()
    return r.json()

@st.cache_data(ttl=60)
def fetch_features(model: str):
    r = requests.get(f"{API_BASE}/features", params={"model": model}, timeout=5)
    r.raise_for_status()
    return r.json()

def risk_badge(level: str) -> str:
    cls = {"High": "risk-high", "Medium": "risk-medium", "Low": "risk-low"}.get(level, "")
    return f'<span class="{cls}">{level}</span>'

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 📊 Employee Turnover Predictor")
st.markdown("Logistic Regression with L1/L2 regularization · Flask API · Streamlit UI")
st.divider()

# ── Check API ─────────────────────────────────────────────────────────────────
try:
    health = requests.get(f"{API_BASE}/health", timeout=3).json()
    st.success(f"✅  API connected — models loaded: {', '.join(health['models_loaded'])}")
except Exception:
    st.error("❌  Cannot reach Flask API on port 5000. Start it with:  `python backend/app.py`")
    st.stop()

# ═══════════════════════════════════════════════════════════════════════════════
# Tabs
# ═══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Model Comparison",
    "🔮 Predict Employee",
    "📁 Batch Prediction",
    "🔑 Feature Importance",
])

# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 — Model Comparison
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Model Comparison — Baseline vs L1 (Lasso) vs L2 (Ridge)")

    metrics = fetch_metrics()

    # KPI cards per model
    cols = st.columns(3)
    for i, mname in enumerate(MODEL_OPTIONS):
        m = metrics[mname]
        with cols[i]:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-val">{m['accuracy']:.1%}</div>
                <div class="metric-lbl">{mname} — Accuracy</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Grouped bar chart
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    colors = ["#7C83FD", "#FF6B6B", "#6BCB77"]

    fig = go.Figure()
    for i, mname in enumerate(MODEL_OPTIONS):
        m = metrics[mname]
        fig.add_trace(go.Bar(
            name=mname,
            x=metric_labels,
            y=[m[k] for k in metric_keys],
            marker_color=colors[i],
            text=[f"{m[k]:.3f}" for k in metric_keys],
            textposition="outside",
        ))

    fig.update_layout(
        barmode="group",
        plot_bgcolor="#0f1117",
        paper_bgcolor="#0f1117",
        font_color="#c9cde0",
        legend=dict(bgcolor="#1e2130", bordercolor="#2d3250", borderwidth=1),
        yaxis=dict(range=[0, 1.12], gridcolor="#2d3250"),
        xaxis=dict(gridcolor="#2d3250"),
        height=380,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Cross-validation scores
    st.subheader("5-Fold Cross-Validation F1")
    cv_data = {mname: metrics[mname] for mname in MODEL_OPTIONS}
    cv_df = pd.DataFrame({
        "Model":       MODEL_OPTIONS,
        "CV F1 Mean":  [cv_data[m]["cv_f1_mean"] for m in MODEL_OPTIONS],
        "CV F1 Std":   [cv_data[m]["cv_f1_std"]  for m in MODEL_OPTIONS],
    })

    fig2 = px.bar(
        cv_df, x="Model", y="CV F1 Mean",
        error_y="CV F1 Std",
        color="Model",
        color_discrete_sequence=colors,
        text="CV F1 Mean",
    )
    fig2.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig2.update_layout(
        plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
        font_color="#c9cde0", showlegend=False,
        yaxis=dict(range=[0, 1], gridcolor="#2d3250"),
        height=300, margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Confusion matrices
    st.subheader("Confusion Matrices")
    cm_cols = st.columns(3)
    for i, mname in enumerate(MODEL_OPTIONS):
        cm = metrics[mname]["confusion_matrix"]
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: Stay", "Actual: Leave"],
            columns=["Pred: Stay", "Pred: Leave"]
        )
        with cm_cols[i]:
            st.markdown(f"**{mname}**")
            st.dataframe(cm_df, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 — Predict Single Employee
# ──────────────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Predict Turnover for a Single Employee")

    chosen_model = st.selectbox("Choose model", MODEL_OPTIONS, key="single_model")

    with st.form("predict_form"):
        st.markdown("#### Employee Details")
        c1, c2, c3 = st.columns(3)

        with c1:
            age              = st.slider("Age", 22, 60, 35)
            monthly_income   = st.slider("Monthly Income ($)", 2000, 20000, 6000, step=500)
            years_company    = st.slider("Years at Company", 0, 34, 5)
            job_satisfaction = st.selectbox("Job Satisfaction (1=Low, 4=High)", [1, 2, 3, 4], index=2)
            work_life        = st.selectbox("Work-Life Balance (1=Bad, 4=Best)", [1, 2, 3, 4], index=2)

        with c2:
            overtime          = st.selectbox("OverTime", ["No (0)", "Yes (1)"], index=0)
            num_companies     = st.slider("No. of Companies Worked", 0, 9, 2)
            distance_home     = st.slider("Distance from Home (km)", 1, 29, 5)
            env_satisfaction  = st.selectbox("Environment Satisfaction", [1, 2, 3, 4], index=2)
            perf_rating       = st.selectbox("Performance Rating", [3, 4], index=0)

        with c3:
            training_times    = st.slider("Training Times Last Year", 0, 6, 3)
            percent_hike      = st.slider("Salary Hike %", 10, 25, 15)
            stock_option      = st.selectbox("Stock Option Level (0–3)", [0, 1, 2, 3], index=1)
            education         = st.selectbox("Education Level (1–5)", [1, 2, 3, 4, 5], index=2)
            job_level         = st.selectbox("Job Level (1–5)", [1, 2, 3, 4, 5], index=1)

        st.markdown("#### Additional Fields")
        ca, cb, cc = st.columns(3)
        with ca:
            yrs_role          = st.slider("Years in Current Role", 0, 18, 3)
            yrs_promo         = st.slider("Years Since Last Promotion", 0, 15, 2)
        with cb:
            total_work        = st.slider("Total Working Years", 0, 40, 10)
            department        = st.selectbox("Department", ["HR (0)", "R&D (1)", "Sales (2)"], index=1)
        with cc:
            marital_status    = st.selectbox("Marital Status", ["Divorced (0)", "Married (1)", "Single (2)"], index=1)
            gender            = st.selectbox("Gender", ["Female (0)", "Male (1)"], index=1)
            biz_travel        = st.selectbox("Business Travel", ["None (0)", "Rarely (1)", "Frequently (2)"], index=1)

        submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

    if submitted:
        payload = {
            "Age":                    age,
            "MonthlyIncome":          monthly_income,
            "YearsAtCompany":         years_company,
            "JobSatisfaction":        job_satisfaction,
            "WorkLifeBalance":        work_life,
            "OverTime":               int(overtime.split("(")[1][0]),
            "NumCompaniesWorked":     num_companies,
            "DistanceFromHome":       distance_home,
            "EnvironmentSatisfaction": env_satisfaction,
            "PerformanceRating":      perf_rating,
            "TrainingTimesLastYear":  training_times,
            "PercentSalaryHike":      percent_hike,
            "StockOptionLevel":       stock_option,
            "Education":              education,
            "JobLevel":               job_level,
            "YearsInCurrentRole":     yrs_role,
            "YearsSinceLastPromotion":yrs_promo,
            "TotalWorkingYears":      total_work,
            "Department":             int(department.split("(")[1][0]),
            "MaritalStatus":          int(marital_status.split("(")[1][0]),
            "Gender":                 int(gender.split("(")[1][0]),
            "BusinessTravel":         int(biz_travel.split("(")[1][0]),
        }

        with st.spinner("Calling prediction API…"):
            resp = requests.post(
                f"{API_BASE}/predict",
                params={"model": chosen_model},
                json=payload,
                timeout=5,
            ).json()

        leave = resp["prediction"] == 1
        box_cls  = "pred-leave" if leave else "pred-stay"
        icon     = "🚨" if leave else "✅"
        color    = "#ff6b6b" if leave else "#6bcb77"

        st.markdown(f"""
        <div class="prediction-box {box_cls}">
            <div class="pred-title" style="color:{color}">{icon} {resp['label']}</div>
            <p style="color:#c9cde0;margin:0">
                Turnover probability: <strong style="color:{color}">{resp['probability']:.1%}</strong>
                &nbsp;·&nbsp; Risk level: <strong style="color:{color}">{resp['risk_level']}</strong>
                &nbsp;·&nbsp; Model: <em>{resp['model']}</em>
            </p>
        </div>""", unsafe_allow_html=True)

        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=resp["probability"] * 100,
            title={"text": "Turnover Risk %", "font": {"color": "#c9cde0"}},
            number={"suffix": "%", "font": {"color": "#c9cde0"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#9599b3"},
                "bar":  {"color": color},
                "bgcolor": "#1e2130",
                "steps": [
                    {"range": [0, 35],  "color": "#1a2a1a"},
                    {"range": [35, 60], "color": "#2a2a1a"},
                    {"range": [60, 100],"color": "#2a1a1a"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "value": 50},
            },
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#0f1117", font_color="#c9cde0",
            height=260, margin=dict(l=30, r=30, t=30, b=10),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 — Batch Prediction
# ──────────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Batch Prediction — Upload a CSV")
    st.info("Upload a CSV with the same feature columns as the training data. "
            "Missing columns will default to 0.")

    batch_model = st.selectbox("Choose model for batch", MODEL_OPTIONS, key="batch_model")
    uploaded = st.file_uploader("Upload employee CSV", type=["csv"])

    if uploaded:
        with st.spinner("Sending to API…"):
            resp = requests.post(
                f"{API_BASE}/predict/batch",
                params={"model": batch_model},
                files={"file": ("upload.csv", uploaded.getvalue(), "text/csv")},
                timeout=15,
            ).json()

        if "error" in resp:
            st.error(resp["error"])
        else:
            # Summary KPIs
            kc1, kc2, kc3, kc4 = st.columns(4)
            kpis = [
                ("Total Employees", resp["total"],    "#7C83FD"),
                ("At Risk (Leave)", resp["at_risk"],  "#FF6B6B"),
                ("Retained (Stay)", resp["retained"], "#6BCB77"),
                ("Risk Rate",       f"{resp['risk_pct']}%", "#FFD93D"),
            ]
            for col, (lbl, val, clr) in zip([kc1, kc2, kc3, kc4], kpis):
                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-val" style="color:{clr}">{val}</div>
                        <div class="metric-lbl">{lbl}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Results table
            results_df = pd.DataFrame(resp["results"])

            def color_risk(val):
                return {
                    "High":   "color: #ff6b6b; font-weight:700",
                    "Medium": "color: #ffd93d; font-weight:700",
                    "Low":    "color: #6bcb77; font-weight:700",
                }.get(val, "")

            st.dataframe(
                results_df.style.applymap(color_risk, subset=["risk_level"]),
                use_container_width=True,
                height=380,
            )

            # Download
            csv_out = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️  Download predictions CSV",
                data=csv_out,
                file_name="turnover_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

            # Pie chart
            fig_pie = px.pie(
                values=[resp["retained"], resp["at_risk"]],
                names=["Will Stay", "Will Leave"],
                color_discrete_sequence=["#6BCB77", "#FF6B6B"],
                hole=0.4,
            )
            fig_pie.update_layout(
                paper_bgcolor="#0f1117", font_color="#c9cde0",
                height=320, margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

    else:
        st.markdown("*No file uploaded yet.*")

        # Generate sample CSV for download
        sample_rows = {
            "Age": [30, 45, 28], "MonthlyIncome": [5000, 12000, 3500],
            "YearsAtCompany": [3, 12, 1], "JobSatisfaction": [3, 4, 1],
            "WorkLifeBalance": [3, 2, 1], "OverTime": [0, 1, 1],
            "NumCompaniesWorked": [2, 5, 0], "DistanceFromHome": [5, 20, 10],
            "EnvironmentSatisfaction": [3, 2, 1], "PerformanceRating": [3, 4, 3],
            "TrainingTimesLastYear": [2, 3, 1], "PercentSalaryHike": [15, 20, 11],
            "StockOptionLevel": [1, 0, 0], "Education": [3, 4, 2],
            "JobLevel": [2, 3, 1], "YearsInCurrentRole": [2, 7, 0],
            "YearsSinceLastPromotion": [1, 4, 0], "TotalWorkingYears": [7, 20, 2],
            "Department": [1, 0, 2], "MaritalStatus": [1, 0, 2],
            "Gender": [0, 1, 1], "BusinessTravel": [1, 2, 0],
        }
        st.download_button(
            "⬇️  Download sample CSV template",
            data=pd.DataFrame(sample_rows).to_csv(index=False).encode(),
            file_name="sample_employees.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ──────────────────────────────────────────────────────────────────────────────
# TAB 4 — Feature Importance
# ──────────────────────────────────────────────────────────────────────────────
with tab4:
    st.subheader("Feature Importance — Logistic Regression Coefficients")
    st.caption("Absolute coefficient magnitude indicates how strongly each feature "
               "influences the prediction. Positive = increases turnover risk.")

    fi_model = st.selectbox("Select model", MODEL_OPTIONS, key="fi_model")

    with st.spinner("Fetching coefficients…"):
        fi_data = fetch_features(fi_model)

    coeff_dict = fi_data["coefficients"]
    fi_df = pd.DataFrame({
        "Feature":     list(coeff_dict.keys()),
        "Coefficient": list(coeff_dict.values()),
    }).sort_values("Coefficient", key=abs, ascending=True)

    colors_fi = [
        "#FF6B6B" if v > 0 else "#6BCB77"
        for v in fi_df["Coefficient"]
    ]

    fig_fi = go.Figure(go.Bar(
        x=fi_df["Coefficient"],
        y=fi_df["Feature"],
        orientation="h",
        marker_color=colors_fi,
        text=[f"{v:+.4f}" for v in fi_df["Coefficient"]],
        textposition="outside",
    ))
    fig_fi.update_layout(
        plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
        font_color="#c9cde0",
        xaxis=dict(gridcolor="#2d3250", zeroline=True, zerolinecolor="#4a4e6a"),
        yaxis=dict(gridcolor="#2d3250"),
        height=580,
        margin=dict(l=20, r=80, t=20, b=20),
    )
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("""
    **Reading the chart**
    - 🔴 Red bars → feature **increases** likelihood of employee leaving
    - 🟢 Green bars → feature **decreases** likelihood of employee leaving
    - Bar length = coefficient magnitude (importance)
    """)

    st.caption(f"Model: **{fi_model}** · "
               f"L1/Lasso drives some coefficients to exactly zero (feature selection). "
               f"Ridge keeps all features but shrinks them.")
