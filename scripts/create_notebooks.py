import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip() + "\n"}


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip() + "\n",
    }


def write_notebook(path, cells):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")


setup = """
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(PROJECT_ROOT)
"""


write_notebook(
    NOTEBOOKS / "01_data_understanding_eda.ipynb",
    [
        markdown(
            """
# Telecom Customer Churn: Data Understanding and EDA

This notebook explores customer demographics, services, contracts, billing behavior, tenure, and churn outcomes in the IBM Telco Customer Churn dataset.
"""
        ),
        code(setup),
        code(
            """
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import RAW_DATA_FILE, REPORTS_DIR, FIGURES_DIR, ensure_project_dirs
from src.data import data_quality_summary, load_telco_data

ensure_project_dirs()
df = load_telco_data(RAW_DATA_FILE)
display(df.head())
data_quality_summary(df)
"""
        ),
        markdown("## Churn Distribution"),
        code(
            """
churn_summary = (
    df["Churn"].value_counts()
    .rename_axis("Churn")
    .reset_index(name="customers")
)
churn_summary["percentage"] = churn_summary["customers"] / len(df) * 100
display(churn_summary)

fig, ax = plt.subplots(figsize=(7, 4))
sns.countplot(data=df, x="Churn", ax=ax)
ax.set_title("Customer Churn Distribution")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "churn_distribution.png", dpi=160)
plt.show()
"""
        ),
        markdown("## Contract, Internet, and Payment Patterns"),
        code(
            """
for column in ["Contract", "InternetService", "PaymentMethod"]:
    summary = pd.crosstab(df[column], df["Churn"], normalize="index") * 100
    display(summary.round(2))

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=df, x=column, y="churn_label", errorbar=None, ax=ax)
    ax.set_ylabel("Churn rate")
    ax.set_title(f"Churn Rate by {column}")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"churn_by_{column.lower()}.png", dpi=160)
    plt.show()
"""
        ),
        markdown("## Tenure and Charges"),
        code(
            """
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack", bins=30, ax=axes[0])
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=axes[1])
axes[0].set_title("Tenure Distribution by Churn")
axes[1].set_title("Monthly Charges by Churn")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "tenure_charges_churn.png", dpi=160)
plt.show()
"""
        ),
        markdown("## EDA Summary"),
        code(
            """
eda_summary = {
    **data_quality_summary(df),
    "month_to_month_churn_rate": float(df.loc[df["Contract"] == "Month-to-month", "churn_label"].mean()),
    "fiber_optic_churn_rate": float(df.loc[df["InternetService"] == "Fiber optic", "churn_label"].mean()),
    "electronic_check_churn_rate": float(df.loc[df["PaymentMethod"] == "Electronic check", "churn_label"].mean()),
}
with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as file:
    json.dump(eda_summary, file, indent=2)
eda_summary
"""
        ),
    ],
)


write_notebook(
    NOTEBOOKS / "02_preprocessing_feature_engineering.ipynb",
    [
        markdown(
            """
# Leakage-Safe Preprocessing and Feature Engineering

This notebook cleans `TotalCharges`, preserves customer IDs for reporting, and creates a stratified train/test split. Missing-value imputation, scaling, and one-hot encoding remain inside model pipelines to prevent leakage.
"""
        ),
        code(setup),
        code(
            """
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CLEANED_DIR, RAW_DATA_FILE, RANDOM_STATE, ensure_project_dirs
from src.data import load_telco_data, save_cleaned_data

ensure_project_dirs()
df = load_telco_data(RAW_DATA_FILE)
"""
        ),
        markdown("## Data Quality"),
        code(
            """
print("Rows:", len(df))
print("Missing TotalCharges:", int(df["TotalCharges"].isna().sum()))
print("Duplicate customer IDs:", int(df["customerID"].duplicated().sum()))
print("Churn rate:", f"{df['churn_label'].mean():.2%}")
"""
        ),
        markdown("## Stratified Split"),
        code(
            """
development_df, test_df = train_test_split(
    df,
    test_size=0.20,
    stratify=df["churn_label"],
    random_state=RANDOM_STATE,
)

train_df, validation_df = train_test_split(
    development_df,
    test_size=0.25,
    stratify=development_df["churn_label"],
    random_state=RANDOM_STATE,
)

save_cleaned_data(train_df, CLEANED_DIR / "train.csv")
save_cleaned_data(validation_df, CLEANED_DIR / "validation.csv")
save_cleaned_data(test_df, CLEANED_DIR / "test.csv")

print("Train:", train_df.shape, "churn rate:", f"{train_df['churn_label'].mean():.2%}")
print("Validation:", validation_df.shape, "churn rate:", f"{validation_df['churn_label'].mean():.2%}")
print("Test:", test_df.shape, "churn rate:", f"{test_df['churn_label'].mean():.2%}")
"""
        ),
        markdown("## Leakage Controls"),
        code(
            """
leakage_controls = {
    "split_before_preprocessing": True,
    "stratified_target_split": True,
    "customer_id_excluded_from_features": True,
    "imputation_inside_pipeline": True,
    "scaling_inside_pipeline": True,
    "encoding_inside_pipeline": True,
}
leakage_controls
"""
        ),
    ],
)


write_notebook(
    NOTEBOOKS / "03_model_comparison.ipynb",
    [
        markdown(
            """
# Churn Model Comparison

This notebook compares interpretable and nonlinear classifiers using the same leakage-safe preprocessing pipeline. PR-AUC is prioritized because churn is imbalanced.
"""
        ),
        code(setup),
        code(
            """
import json
import pandas as pd

from src.config import CLEANED_DIR, FEATURE_COLUMNS, MODELS_DIR, REPORTS_DIR, ensure_project_dirs
from src.evaluate import compare_models
from src.modeling import candidate_models, save_model

ensure_project_dirs()
train_df = pd.read_csv(CLEANED_DIR / "train.csv")
validation_df = pd.read_csv(CLEANED_DIR / "validation.csv")
X_train, y_train = train_df[FEATURE_COLUMNS], train_df["churn_label"]
X_validation = validation_df[FEATURE_COLUMNS]
y_validation = validation_df["churn_label"]
"""
        ),
        markdown("## Train Candidate Models"),
        code(
            """
models = candidate_models()
fitted_models = {}

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    fitted_models[name] = model

comparison, detailed_results = compare_models(fitted_models, X_validation, y_validation)
display(comparison)
comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

with open(REPORTS_DIR / "model_metrics.json", "w", encoding="utf-8") as file:
    json.dump(detailed_results, file, indent=2)
"""
        ),
        markdown("## Save Best Model"),
        code(
            """
best_model_name = comparison.iloc[0]["model"]
best_model = fitted_models[best_model_name]
save_model(best_model, MODELS_DIR / "churn_model.pkl")

with open(REPORTS_DIR / "best_model.json", "w", encoding="utf-8") as file:
    json.dump({"model_name": best_model_name}, file, indent=2)

print("Best model by PR-AUC:", best_model_name)
"""
        ),
    ],
)


write_notebook(
    NOTEBOOKS / "04_threshold_tuning_and_calibration.ipynb",
    [
        markdown(
            """
# Threshold Tuning and Retention Economics

A default 0.50 threshold is not automatically optimal for customer retention. This notebook compares precision, recall, F1, and expected retention value across thresholds.
"""
        ),
        code(setup),
        code(
            """
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from src.business import retention_value_table
from src.config import CLEANED_DIR, FEATURE_COLUMNS, FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from src.evaluate import evaluate_probabilities, threshold_table
from src.modeling import candidate_models, load_model, save_model

train_df = pd.read_csv(CLEANED_DIR / "train.csv")
validation_df = pd.read_csv(CLEANED_DIR / "validation.csv")
test_df = pd.read_csv(CLEANED_DIR / "test.csv")
X_validation = validation_df[FEATURE_COLUMNS]
y_validation = validation_df["churn_label"]
X_test = test_df[FEATURE_COLUMNS]
y_test = test_df["churn_label"]
model = load_model(MODELS_DIR / "churn_model.pkl")
validation_probabilities = model.predict_proba(X_validation)[:, 1]
test_probabilities = model.predict_proba(X_test)[:, 1]
"""
        ),
        markdown("## Probability Calibration"),
        code(
            """
fraction_positive, mean_predicted = calibration_curve(y_test, test_probabilities, n_bins=10, strategy="quantile")
brier_score = brier_score_loss(y_test, test_probabilities)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot([0, 1], [0, 1], "--", label="Perfect calibration")
ax.plot(mean_predicted, fraction_positive, marker="o", label="Churn model")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed churn rate")
ax.set_title(f"Probability Calibration (Brier score: {brier_score:.3f})")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "probability_calibration.png", dpi=160)
plt.show()

print("Brier score:", round(brier_score, 4))
"""
        ),
        markdown("## Classification Thresholds"),
        code(
            """
threshold_results = threshold_table(y_validation, validation_probabilities)
display(threshold_results.sort_values("f1", ascending=False).head(10))
threshold_results.to_csv(REPORTS_DIR / "threshold_metrics.csv", index=False)
"""
        ),
        markdown("## Retention Value Assumptions"),
        code(
            """
value_results = retention_value_table(
    y_validation.to_numpy(),
    validation_probabilities,
    thresholds=np.arange(0.05, 0.81, 0.01),
    contact_cost=10,
    retained_customer_value=250,
    offer_acceptance_rate=0.30,
)
display(value_results.sort_values("expected_net_value", ascending=False).head(10))
value_results.to_csv(REPORTS_DIR / "retention_value_by_threshold.csv", index=False)
"""
        ),
        markdown("## Select Deployment Threshold"),
        code(
            """
best_threshold = float(value_results.loc[value_results["expected_net_value"].idxmax(), "threshold"])
validation_metrics = evaluate_probabilities(y_validation, validation_probabilities, threshold=best_threshold)
test_metrics = evaluate_probabilities(y_test, test_probabilities, threshold=best_threshold)

with open(REPORTS_DIR / "best_model.json", "r", encoding="utf-8") as file:
    best_model_name = json.load(file)["model_name"]

deployment_model = candidate_models()[best_model_name]
development_df = pd.concat([train_df, validation_df], ignore_index=True)
deployment_model.fit(development_df[FEATURE_COLUMNS], development_df["churn_label"])
save_model(deployment_model, MODELS_DIR / "churn_model.pkl")

deployment_config = {
    "model_name": best_model_name,
    "threshold": best_threshold,
    "contact_cost": 10,
    "retained_customer_value": 250,
    "offer_acceptance_rate": 0.30,
    "validation_metrics": {k: v for k, v in validation_metrics.items() if isinstance(v, float)},
    "test_metrics": {k: v for k, v in test_metrics.items() if isinstance(v, float)},
}

with open(MODELS_DIR / "deployment_config.json", "w", encoding="utf-8") as file:
    json.dump(deployment_config, file, indent=2)

deployment_config
"""
        ),
    ],
)


write_notebook(
    NOTEBOOKS / "05_explainability_and_customer_segments.ipynb",
    [
        markdown(
            """
# Explainability and Customer Risk Segmentation

This notebook uses permutation importance, scores all customers, and creates low/medium/high churn-risk segments for retention planning.
"""
        ),
        code(setup),
        code(
            """
import json
import pandas as pd
from sklearn.inspection import permutation_importance

from src.business import assign_risk_segment
from src.config import FEATURE_COLUMNS, MODELS_DIR, RAW_DATA_FILE, REPORTS_DIR, ensure_project_dirs
from src.data import load_telco_data
from src.modeling import load_model

ensure_project_dirs()
df = load_telco_data(RAW_DATA_FILE)
model = load_model(MODELS_DIR / "churn_model.pkl")
"""
        ),
        markdown("## Permutation Importance"),
        code(
            """
sample = df.sample(n=min(2500, len(df)), random_state=42)
result = permutation_importance(
    model,
    sample[FEATURE_COLUMNS],
    sample["churn_label"],
    scoring="average_precision",
    n_repeats=5,
    random_state=42,
    n_jobs=-1,
)

importance = pd.DataFrame(
    {
        "feature": FEATURE_COLUMNS,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }
).sort_values("importance_mean", ascending=False)

display(importance.head(15))
importance.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)
"""
        ),
        markdown("## Score and Segment Customers"),
        code(
            """
df["churn_probability"] = model.predict_proba(df[FEATURE_COLUMNS])[:, 1]
df["risk_segment"] = assign_risk_segment(df["churn_probability"])

risk_summary = df.groupby("risk_segment", observed=False).agg(
    customers=("customerID", "count"),
    average_churn_probability=("churn_probability", "mean"),
    actual_churn_rate=("churn_label", "mean"),
).reset_index()

display(risk_summary)
df.to_csv(REPORTS_DIR / "customer_risk_scores.csv", index=False)
risk_summary.to_csv(REPORTS_DIR / "risk_segment_summary.csv", index=False)
"""
        ),
        markdown("## App Examples"),
        code(
            """
examples = pd.concat(
    [
        df.sort_values("churn_probability").head(5),
        df.iloc[(df["churn_probability"] - 0.50).abs().argsort()[:5]],
        df.sort_values("churn_probability", ascending=False).head(5),
    ],
    ignore_index=True,
)
examples.to_csv(REPORTS_DIR / "example_customers.csv", index=False)
display(examples[["customerID", "Contract", "tenure", "MonthlyCharges", "churn_probability", "risk_segment"]])
"""
        ),
    ],
)


print(f"Created notebooks in {NOTEBOOKS}")
