# ==============================================================
# AURELIA BANKING | BANK LOAN APPROVAL PREDICTION
# Streamlit web application based on the Bank Loan.ipynb workflow
#
# Run:
#   pip install streamlit pandas numpy scikit-learn plotly
#   streamlit run app.py
#
# Keep bank_loan.csv in the same folder, or upload it in the sidebar.
# Required columns:
#   Age, Income, CreditScore, EmploymentStatus, Approved
# Target: Approved (0 = Not Approved, 1 = Approved)
# ==============================================================

from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)

# ---------------------------- PAGE SETUP ----------------------------
st.set_page_config(
    page_title="Aurelia | Loan Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------- DESIGN -------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {
 --navy:#10263F; --blue:#173B5E; --gold:#C6A66B;
 --ivory:#F5F3EE; --ink:#1D2D3E; --muted:#778596;
 --line:#E4E8ED; --green:#26745B;
}
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:var(--ivory); color:var(--ink);}
.block-container {max-width:1480px; padding-top:1.5rem; padding-bottom:3rem;}
[data-testid="stSidebar"] {background:var(--navy);}
[data-testid="stSidebar"] * {color:#F7F5F0;}
[data-testid="stSidebar"] hr {border-color:#38516A;}
h1,h2,h3 {font-family:'Manrope',sans-serif; color:var(--navy);}
.hero {
 background:linear-gradient(115deg,#10263F,#173B5E 70%,#244B68);
 color:white; padding:30px 34px; border-radius:18px; margin-bottom:24px;
 border:1px solid rgba(198,166,107,.45);
 box-shadow:0 12px 30px rgba(16,38,63,.12);
}
.hero .eyebrow {color:#D8BD8D; letter-spacing:2px; font-size:10px; font-weight:700;}
.hero h1 {color:white; font-size:31px; font-weight:800; margin:7px 0;}
.hero p {color:#D7E0E8; margin:0; font-size:14px;}
.metric {
 background:#fff; border:1px solid var(--line); border-radius:13px;
 padding:18px 19px; min-height:108px;
 box-shadow:0 4px 14px rgba(16,38,63,.035);
}
.metric-label {font-size:10px; color:var(--muted); letter-spacing:1.2px; font-weight:700;}
.metric-value {font-family:'Manrope'; color:var(--navy); font-size:27px; font-weight:800; margin-top:8px;}
.metric-note {font-size:11px; color:#8995A2; margin-top:2px;}
.panel {
 background:white; border:1px solid var(--line); border-radius:14px;
 padding:19px 21px; margin:10px 0;
 box-shadow:0 4px 14px rgba(16,38,63,.025);
}
.kicker {font-size:10px; letter-spacing:1.7px; font-weight:700; color:#A1824D; text-transform:uppercase;}
.muted {color:var(--muted); font-size:12px;}
div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button {
 background:var(--navy); color:white; border:1px solid var(--navy);
 border-radius:8px; font-weight:700; padding:9px 16px;
}
div.stButton > button:hover, div.stFormSubmitButton > button:hover, div.stDownloadButton > button:hover {
 background:var(--blue); color:white; border-color:var(--gold);
}
.stTabs [data-baseweb="tab-list"] {gap:7px;}
.stTabs [data-baseweb="tab"] {background:#E9E8E2; border-radius:8px 8px 0 0; padding:9px 16px;}
.stTabs [aria-selected="true"] {background:white !important; color:var(--navy) !important;}
div[data-testid="stDataFrame"] {border:1px solid var(--line); border-radius:10px; overflow:hidden;}
.footer {text-align:center; color:#8793A1; font-size:11px; padding:25px 0 5px;}
</style>
""", unsafe_allow_html=True)


def metric_card(label, value, note=""):
    st.markdown(
        f"""<div class="metric">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
        </div>""",
        unsafe_allow_html=True
    )


def normalize_target(series):
    """Accept 0/1 and common Yes/No target labels."""
    if pd.api.types.is_numeric_dtype(series):
        values = set(pd.Series(series.dropna()).unique())
        if values.issubset({0, 1, 0.0, 1.0}):
            return pd.to_numeric(series, errors="coerce")
    mapping = {
        "0": 0, "no": 0, "not approved": 0, "rejected": 0,
        "false": 0, "1": 1, "yes": 1, "approved": 1, "true": 1
    }
    return series.astype(str).str.strip().str.lower().map(mapping)


@st.cache_data(show_spinner=False)
def load_csv(file_bytes):
    return pd.read_csv(BytesIO(file_bytes))


def clean_dataset(raw):
    required = ["Age", "Income", "CreditScore", "EmploymentStatus", "Approved"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError("Required column(s) missing: " + ", ".join(missing))

    data = raw[required].copy()
    for col in ["Age", "Income", "CreditScore"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["EmploymentStatus"] = data["EmploymentStatus"].astype("string").str.strip()
    data["Approved"] = normalize_target(data["Approved"])
    data = data.dropna(subset=required).copy()
    data["Approved"] = data["Approved"].astype(int)

    if data.empty:
        raise ValueError("No usable records remain after cleaning.")
    if data["Approved"].nunique() != 2:
        raise ValueError("Approved must contain both classes: 0 and 1.")
    if data["Approved"].value_counts().min() < 2:
        raise ValueError("At least two records are needed in each target class.")
    return data


@st.cache_resource(show_spinner="Training Logistic Regression model...")
def train_pipeline(data_json):
    # This reproduces the notebook's LabelEncoder + StandardScaler
    # + LogisticRegression workflow.
    data = pd.read_json(BytesIO(data_json.encode("utf-8")), orient="records")
    data["EmploymentStatus"] = data["EmploymentStatus"].astype(str)

    encoder = LabelEncoder()
    data["EmploymentEncoded"] = encoder.fit_transform(data["EmploymentStatus"])

    features = ["Age", "Income", "CreditScore", "EmploymentEncoded"]
    X = data[features]
    y = data["Approved"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "auc": roc_auc_score(y_test, probabilities)
    }
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    report = classification_report(
        y_test, predictions,
        labels=[0, 1],
        target_names=["Not Approved", "Approved"],
        output_dict=True,
        zero_division=0
    )
    fpr, tpr, _ = roc_curve(y_test, probabilities)

    return encoder, scaler, model, metrics, matrix, report, fpr, tpr


# ---------------------------- SIDEBAR --------------------------------
with st.sidebar:
    st.markdown(
        "<div style='font-family:Manrope;font-size:23px;font-weight:800;letter-spacing:1px'>AURELIA<span style='color:#C6A66B'>.</span></div>",
        unsafe_allow_html=True
    )
    st.caption("PRIVATE BANKING  /  CREDIT ANALYTICS")
    st.markdown("---")
    page = st.radio(
        "MAIN MENU",
        ["Executive Overview", "Loan Prediction", "Model Performance", "Dataset Explorer"]
    )
    st.markdown("---")
    st.markdown("**DATA SOURCE**")
    upload = st.file_uploader("Upload bank_loan.csv", type=["csv"])
    st.caption("Required fields: Age, Income, CreditScore, EmploymentStatus, Approved")
    st.markdown("---")
    st.caption("SECURE • RESPONSIBLE • DATA-LED")


# ---------------------------- DATA LOAD ------------------------------
try:
    if upload is not None:
        raw_df = load_csv(upload.getvalue())
        source_name = upload.name
    else:
        csv_path = Path(__file__).resolve().parent / "bank_loan.csv"
        if csv_path.exists():
            raw_df = pd.read_csv(csv_path)
            source_name = "bank_loan.csv"
        else:
            raw_df = None
            source_name = "No dataset loaded"

    if raw_df is not None:
        df = clean_dataset(raw_df)
        encoder, scaler, model, metrics, cm, report, fpr, tpr = train_pipeline(
            df.to_json(orient="records")
        )
    else:
        df = None
except Exception as error:
    st.error(f"Could not load or train the dataset: {error}")
    st.stop()


# ---------------------------- PAGE HEADER ----------------------------
st.markdown("""
<div class="hero">
 <div class="eyebrow">AURELIA PRIVATE BANKING &nbsp; / &nbsp; CREDIT ANALYTICS</div>
 <h1>Loan Approval Intelligence</h1>
 <p>A refined analytics workspace for understanding loan applications and model predictions.</p>
</div>
""", unsafe_allow_html=True)

if df is None:
    st.warning("Dataset not found. Upload your CSV in the sidebar or place bank_loan.csv beside app.py.")
    st.markdown("""
    <div class="panel">
      <div class="kicker">DATA CONNECTION</div>
      <h3>Connect your bank loan dataset</h3>
      <p class="muted">The application uses the same input features and Logistic Regression workflow as your Bank Loan notebook.</p>
      <b>Required CSV columns</b><br><br>
      <code>Age, Income, CreditScore, EmploymentStatus, Approved</code>
      <p class="muted">Approved: 0 = Not Approved, 1 = Approved.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ------------------------- EXECUTIVE OVERVIEW ------------------------
if page == "Executive Overview":
    st.markdown("### Portfolio at a glance")
    st.markdown(
        f"<p class='muted'>Source: {source_name} &nbsp; • &nbsp; {len(df):,} usable applications</p>",
        unsafe_allow_html=True
    )

    approval_rate = df["Approved"].mean()
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("TOTAL APPLICATIONS", f"{len(df):,}", "Records after cleaning")
    with c2: metric_card("APPROVAL RATE", f"{approval_rate:.1%}", "Historical approved share")
    with c3: metric_card("AVERAGE CREDIT SCORE", f"{df['CreditScore'].mean():,.0f}", "Across applicants")
    with c4: metric_card("AVERAGE INCOME", f"{df['Income'].mean():,.0f}", "Dataset currency / unit")

    left, right = st.columns(2)
    with left:
        st.markdown("<div class='panel'><div class='kicker'>APPLICATION OUTCOME</div><h3>Approval distribution</h3>", unsafe_allow_html=True)
        outcome = df["Approved"].map({0: "Not Approved", 1: "Approved"}).value_counts().rename_axis("Decision").reset_index(name="Applications")
        fig = px.pie(
            outcome, names="Decision", values="Applications", hole=.66,
            color="Decision",
            color_discrete_map={"Approved": "#26745B", "Not Approved": "#C6A66B"}
        )
        fig.update_traces(textposition="outside", textinfo="percent+label")
        fig.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10), paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='panel'><div class='kicker'>APPLICANT PROFILE</div><h3>Employment status</h3>", unsafe_allow_html=True)
        employment_counts = df["EmploymentStatus"].value_counts().rename_axis("Employment Status").reset_index(name="Applicants")
        fig = px.bar(employment_counts, x="Employment Status", y="Applicants", color_discrete_sequence=["#173B5E"])
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), paper_bgcolor="white", plot_bgcolor="white", xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Model performance snapshot")
    st.caption("Logistic Regression • 75% training / 25% testing • random_state = 42")
    metric_cols = st.columns(5)
    for col, (label, key) in zip(metric_cols, [
        ("ACCURACY", "accuracy"), ("PRECISION", "precision"),
        ("RECALL", "recall"), ("F1 SCORE", "f1"), ("ROC AUC", "auc")
    ]):
        with col:
            metric_card(label, f"{metrics[key]:.1%}")


# ---------------------------- LOAN PREDICTION -------------------------
elif page == "Loan Prediction":
    st.markdown("### Applicant assessment")
    st.markdown("<p class='muted'>Enter the applicant's information to calculate an estimated loan approval probability.</p>", unsafe_allow_html=True)

    col_form, col_result = st.columns([1, 1.05])
    with col_form:
        st.markdown("<div class='panel'><div class='kicker'>APPLICATION INPUT</div><h3>Applicant details</h3>", unsafe_allow_html=True)
        with st.form("applicant_form"):
            age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
            income = st.number_input("Income", min_value=0, value=190000, step=5000)
            credit = st.number_input("Credit score", min_value=0, max_value=1000, value=700, step=10)
            employment_options = sorted(df["EmploymentStatus"].astype(str).unique().tolist())
            employment = st.selectbox("Employment status", employment_options)
            threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05)
            submitted = st.form_submit_button("Evaluate application", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_result:
        st.markdown("<div class='panel'><div class='kicker'>MODEL OUTPUT</div><h3>Prediction result</h3>", unsafe_allow_html=True)
        if submitted:
            applicant = pd.DataFrame([{
                "Age": age,
                "Income": income,
                "CreditScore": credit,
                "EmploymentEncoded": encoder.transform([employment])[0]
            }])
            applicant_scaled = scaler.transform(applicant)
            probability = float(model.predict_proba(applicant_scaled)[0, 1])
            predicted_class = int(probability >= threshold)

            if predicted_class == 1:
                result_text, result_color = "Likely Approved", "#26745B"
            else:
                result_text, result_color = "Likely Not Approved", "#A66B36"

            st.markdown(
                f"""<div style='background:#F5F7F5;border:1px solid #E2E8E3;border-radius:12px;padding:20px'>
                <div style='font-size:10px;letter-spacing:1px;color:#778596;font-weight:700'>ESTIMATED APPROVAL PROBABILITY</div>
                <div style='font-family:Manrope;font-size:43px;font-weight:800;color:{result_color}'>{probability:.1%}</div>
                <div style='font-weight:700;color:{result_color}'>{result_text}</div>
                </div>""",
                unsafe_allow_html=True
            )
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                number={"suffix": "%", "font": {"color": "#10263F", "size": 25}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": result_color},
                    "bgcolor": "#F2F0EA",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, threshold * 100], "color": "#ECE9E1"},
                        {"range": [threshold * 100, 100], "color": "#E2EBE5"}
                    ],
                    "threshold": {
                        "line": {"color": "#10263F", "width": 3},
                        "thickness": .8,
                        "value": threshold * 100
                    }
                }
            ))
            gauge.update_layout(height=230, margin=dict(t=20, b=5, l=15, r=15), paper_bgcolor="white")
            st.plotly_chart(gauge, use_container_width=True)
            st.caption(f"Threshold used: {threshold:.0%}. The model's probability is an estimate.")
        else:
            st.info("Fill in the applicant details and click **Evaluate application**.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.warning(
        "Educational project only. This prediction must not be used as an actual lending decision. "
        "Real credit decisions require validated data, fairness testing, regulatory review and human oversight."
    )


# --------------------------- MODEL PERFORMANCE ------------------------
elif page == "Model Performance":
    st.markdown("### Logistic Regression evaluation")
    st.caption("Metrics are calculated from the held-out test data, not hard-coded example values.")

    cols = st.columns(5)
    for col, (label, key) in zip(cols, [
        ("ACCURACY", "accuracy"), ("PRECISION", "precision"),
        ("RECALL", "recall"), ("F1 SCORE", "f1"), ("ROC AUC", "auc")
    ]):
        with col:
            metric_card(label, f"{metrics[key]:.2%}")

    left, right = st.columns(2)
    with left:
        st.markdown("<div class='panel'><div class='kicker'>CLASSIFICATION ERRORS</div><h3>Confusion matrix</h3>", unsafe_allow_html=True)
        cm_fig = px.imshow(
            cm, text_auto=True,
            x=["Predicted: No", "Predicted: Yes"],
            y=["Actual: No", "Actual: Yes"],
            color_continuous_scale=[[0, "#F3EFE7"], [1, "#173B5E"]],
            aspect="auto"
        )
        cm_fig.update_layout(coloraxis_showscale=False, margin=dict(t=10, b=10, l=10, r=10), paper_bgcolor="white")
        st.plotly_chart(cm_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='panel'><div class='kicker'>MODEL DISCRIMINATION</div><h3>ROC curve</h3>", unsafe_allow_html=True)
        roc_fig = go.Figure()
        roc_fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines",
            name=f"Logistic Regression (AUC {metrics['auc']:.2f})",
            line=dict(color="#173B5E", width=3)
        ))
        roc_fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Random baseline",
            line=dict(color="#C6A66B", dash="dash")
        ))
        roc_fig.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="white", plot_bgcolor="white",
            legend=dict(orientation="h", y=-.22)
        )
        st.plotly_chart(roc_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Classification report")
    report_df = pd.DataFrame(report).T
    st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)
    st.info("ROC AUC measures how well the model ranks the two classes. An AUC score is not the same as prediction accuracy.")


# ----------------------------- DATA EXPLORER --------------------------
elif page == "Dataset Explorer":
    st.markdown("### Dataset explorer")
    st.markdown(f"<p class='muted'>Loaded file: {source_name}</p>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1: metric_card("ROWS", f"{len(df):,}")
    with c2: metric_card("FEATURES", "4", "Age, Income, CreditScore, EmploymentStatus")
    with c3: metric_card("MISSING VALUES", f"{int(df.isna().sum().sum()):,}", "After required-field cleaning")

    tab_preview, tab_summary, tab_stats = st.tabs(["Data preview", "Column information", "Statistics"])
    with tab_preview:
        st.dataframe(df.head(200), use_container_width=True, hide_index=True)
    with tab_summary:
        summary = pd.DataFrame({
            "Column": df.columns,
            "Data type": [str(df[c].dtype) for c in df.columns],
            "Missing values": [int(df[c].isna().sum()) for c in df.columns],
            "Unique values": [int(df[c].nunique()) for c in df.columns]
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)
    with tab_stats:
        st.dataframe(df.describe(include="all").T, use_container_width=True)

    cleaned_csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download cleaned dataset",
        data=cleaned_csv,
        file_name="cleaned_bank_loan.csv",
        mime="text/csv"
    )

# ------------------------------- FOOTER ------------------------------
st.markdown(
    "<div class='footer'>AURELIA PRIVATE BANKING &nbsp; • &nbsp; LOAN APPROVAL ANALYTICS &nbsp; • &nbsp; EDUCATIONAL DEMONSTRATION</div>",
    unsafe_allow_html=True
)
