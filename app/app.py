import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.business import assign_risk_segment
from src.config import FEATURE_COLUMNS, MODELS_DIR, REPORTS_DIR
from src.modeling import load_model


@st.cache_resource
def load_artifacts():
    model_path = MODELS_DIR / "churn_model.pkl"
    config_path = MODELS_DIR / "deployment_config.json"
    if not model_path.exists() or not config_path.exists():
        return None, None
    model = load_model(model_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return model, config


@st.cache_data
def load_examples():
    path = REPORTS_DIR / "example_customers.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def score_customers(model, customers: pd.DataFrame, threshold: float) -> pd.DataFrame:
    scored = customers.copy()
    scored["churn_probability"] = model.predict_proba(scored[FEATURE_COLUMNS])[:, 1]
    scored["risk_segment"] = assign_risk_segment(scored["churn_probability"])
    scored["retention_target"] = scored["churn_probability"] >= threshold
    return scored


def retention_action(probability: float, contract: str) -> str:
    if probability >= 0.60:
        if contract == "Month-to-month":
            return "Prioritize outreach and offer a longer-term contract incentive."
        return "Prioritize outreach and review service or billing pain points."
    if probability >= 0.30:
        return "Monitor the account and consider a targeted engagement offer."
    return "No immediate intervention; continue normal customer engagement."


st.set_page_config(page_title="Telecom Customer Retention", layout="wide")
st.title("Telecom Customer Retention Dashboard")
st.caption("Churn risk scoring, retention targeting, and customer portfolio analysis")

model, deployment_config = load_artifacts()

if model is None:
    st.warning("Demo mode: trained model artifacts are not available.")

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Project", "Telecom Churn")
    col2.metric("ML Task", "Classification")
    col3.metric("Application", "Customer Retention")

    st.markdown("""
    ### About this project

    This machine learning project predicts customer churn
    in the telecommunications sector.

    **Project objectives:**
    - Identify customers at risk of leaving.
    - Analyze customer behavior and service usage.
    - Compare machine learning classification models.
    - Support targeted customer retention strategies.

    ### Technologies used

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Streamlit
    - Matplotlib and Seaborn

    ### Project workflow

    1. Data understanding and exploratory analysis
    2. Data preprocessing and feature engineering
    3. Machine learning model comparison
    4. Threshold tuning and calibration
    5. Model explainability and customer segmentation
    """)

    st.info(
        "Prediction functionality requires the trained model artifacts. "
        "This deployment is currently displaying project information only."
    )

    st.stop()

threshold = float(deployment_config["threshold"])
score_tab, examples_tab, batch_tab = st.tabs(["Customer Risk Score", "Customer Portfolio", "Batch CSV"])

with score_tab:
    st.subheader("Customer Profile")
    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.toggle("Senior citizen")
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)

    with col2:
        phone_service = st.selectbox("Phone service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])

    with col3:
        payment_method = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input("Monthly charges", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
        total_charges = st.number_input(
            "Total charges",
            min_value=0.0,
            max_value=10000.0,
            value=float(monthly_charges * max(tenure, 1)),
            step=10.0,
        )

    st.markdown("#### Internet Services")
    service_cols = st.columns(6)
    internet_options = ["No", "Yes", "No internet service"]
    online_security = service_cols[0].selectbox("Online security", internet_options)
    online_backup = service_cols[1].selectbox("Online backup", internet_options)
    device_protection = service_cols[2].selectbox("Device protection", internet_options)
    tech_support = service_cols[3].selectbox("Tech support", internet_options)
    streaming_tv = service_cols[4].selectbox("Streaming TV", internet_options)
    streaming_movies = service_cols[5].selectbox("Streaming movies", internet_options)

    customer = pd.DataFrame(
        [
            {
                "SeniorCitizen": int(senior),
                "tenure": tenure,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                "gender": gender,
                "Partner": partner,
                "Dependents": dependents,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment_method,
            }
        ]
    )

    if st.button("Score churn risk", type="primary"):
        scored = score_customers(model, customer, threshold)
        probability = float(scored.loc[0, "churn_probability"])
        segment = str(scored.loc[0, "risk_segment"])

        result_cols = st.columns(3)
        result_cols[0].metric("Churn probability", f"{probability:.1%}")
        result_cols[1].metric("Risk segment", segment)
        result_cols[2].metric("Retention target", "Yes" if probability >= threshold else "No")
        st.info(retention_action(probability, contract))
        st.caption(f"Deployment threshold: {threshold:.2f}")

with examples_tab:
    examples = load_examples()
    if examples.empty:
        st.info("Example customers are created by notebook 05.")
    else:
        st.subheader("Example Customer Portfolio")
        selected = st.selectbox(
            "Customer",
            examples.index,
            format_func=lambda index: (
                f"{examples.loc[index, 'customerID']} | "
                f"{examples.loc[index, 'risk_segment']} risk | "
                f"{examples.loc[index, 'churn_probability']:.1%}"
            ),
        )
        customer_row = examples.loc[[selected]]
        scored = score_customers(model, customer_row, threshold)
        probability = float(scored.loc[selected, "churn_probability"])

        cols = st.columns(4)
        cols[0].metric("Customer", examples.loc[selected, "customerID"])
        cols[1].metric("Churn probability", f"{probability:.1%}")
        cols[2].metric("Contract", examples.loc[selected, "Contract"])
        cols[3].metric("Tenure", f"{int(examples.loc[selected, 'tenure'])} months")
        st.dataframe(customer_row.T.rename(columns={selected: "value"}), use_container_width=True)

with batch_tab:
    st.subheader("Batch Customer Scoring")
    uploaded = st.file_uploader("Upload a customer CSV", type=["csv"])
    if uploaded is not None:
        uploaded_df = pd.read_csv(uploaded)
        missing = [column for column in FEATURE_COLUMNS if column not in uploaded_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            scored = score_customers(model, uploaded_df, threshold)
            summary = scored["risk_segment"].value_counts().rename_axis("risk_segment").reset_index(name="customers")
            st.bar_chart(summary, x="risk_segment", y="customers")
            st.dataframe(
                scored.sort_values("churn_probability", ascending=False),
                hide_index=True,
                use_container_width=True,
            )
            st.download_button(
                "Download scored customers",
                scored.to_csv(index=False).encode("utf-8"),
                file_name="scored_customers.csv",
                mime="text/csv",
            )

