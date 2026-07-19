# Telecom Customer Churn Prediction

A customer-retention machine learning project built with the IBM Telco Customer Churn dataset. The project predicts churn probability, compares multiple classifiers, tunes the deployment threshold using retention economics, explains model behavior, and segments customers into actionable risk groups.

## Project Goals

- Identify customers at risk of leaving
- Build leakage-safe preprocessing and modeling pipelines
- Compare interpretable and nonlinear classifiers
- Evaluate ROC-AUC and PR-AUC alongside precision, recall, and F1
- Select a deployment threshold using retention-value assumptions
- Explain churn drivers with permutation importance
- Segment customers into low, medium, and high-risk groups
- Provide individual and batch scoring through Streamlit

## Dataset

Dataset: IBM Telco Customer Churn  
File: `WA_Fn-UseC_-Telco-Customer-Churn.csv`

The dataset contains 7,043 fictional telecom customers and 21 columns covering:

- customer demographics
- tenure and account information
- phone and internet services
- contract and billing preferences
- monthly and total charges
- churn outcome

| Item | Value |
|---|---:|
| Customers | 7,043 |
| Churned customers | 1,869 |
| Retained customers | 5,174 |
| Churn rate | 26.54% |
| Blank `TotalCharges` values | 11 |

## Project Structure

```text
telecom-customer-churn-prediction/
├── Dataset/
│   ├── raw/
│   └── cleaned/
├── Models/
├── app/
│   └── app.py
├── notebooks/
│   ├── 01_data_understanding_eda.ipynb
│   ├── 02_preprocessing_feature_engineering.ipynb
│   ├── 03_model_comparison.ipynb
│   ├── 04_threshold_tuning_and_calibration.ipynb
│   └── 05_explainability_and_customer_segments.ipynb
├── reports/
├── scripts/
├── src/
├── requirements.txt
└── README.md
```

## Notebook Workflow

1. `01_data_understanding_eda.ipynb`
   - validates data quality and churn balance
   - explores contracts, internet services, payments, tenure, and charges
   - exports EDA figures and summary metrics

2. `02_preprocessing_feature_engineering.ipynb`
   - converts `TotalCharges` safely
   - creates stratified train, validation, and test splits
   - documents leakage controls
   - keeps imputation, scaling, and encoding inside model pipelines

3. `03_model_comparison.ipynb`
   - compares Logistic Regression, Random Forest, and HistGradientBoosting on validation data
   - evaluates accuracy, precision, recall, F1, ROC-AUC, and PR-AUC
   - saves the best model by PR-AUC

4. `04_threshold_tuning_and_calibration.ipynb`
   - selects the classification threshold using validation data
   - reports final performance once on the untouched test split
   - models expected retention value across thresholds
   - saves the selected deployment threshold

5. `05_explainability_and_customer_segments.ipynb`
   - calculates permutation importance
   - scores all customers
   - creates low, medium, and high-risk segments
   - prepares customer examples for the Streamlit app

## Modeling Approach

Candidate models:

- Logistic Regression with balanced class weights
- Random Forest with balanced subsampling
- HistGradientBoosting with regularization

The best model is selected by PR-AUC because churn is imbalanced. A separate business threshold is then selected using configurable assumptions for contact cost, retained-customer value, and offer acceptance rate.

## Results

### Validation Model Comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | **0.8048** | **0.6749** | **0.5107** | **0.5814** | **0.8376** | **0.6489** |
| Logistic Regression | 0.7480 | 0.5166 | 0.7888 | 0.6243 | 0.8362 | 0.6424 |
| Random Forest | 0.7771 | 0.5664 | 0.6845 | 0.6199 | 0.8339 | 0.6264 |

### Tuned HistGradientBoosting — Untouched Test Set

Selected threshold: **0.13** (optimized for retention value on validation data)

| Metric | Value |
|---|---:|
| Accuracy | 0.6664 |
| Precision | 0.4380 |
| Recall | 0.9064 |
| F1 | 0.5906 |
| ROC-AUC | 0.8449 |
| PR-AUC | 0.6574 |

### Customer Risk Segments

| Segment | Customers | Avg Predicted Probability | Actual Churn Rate |
|---|---:|---:|---:|
| Low | 4,417 | 0.095 | 8.3% |
| Medium | 1,639 | 0.441 | 45.8% |
| High | 987 | 0.737 | 76.2% |

### Top Permutation Importance Features

1. tenure (0.159)
2. Contract (0.125)
3. MonthlyCharges (0.043)
4. TotalCharges (0.041)
5. InternetService (0.041)

## Streamlit Retention Dashboard

After running notebooks `01` through `05`:

```bash
streamlit run app/app.py
```

The dashboard supports:

- individual customer churn scoring
- risk segment and retention-target decisions
- customer portfolio examples
- batch CSV scoring
- downloadable scored-customer results

<img width="1512" height="982" alt="Screenshot 2026-07-19 at 6 04 15 PM" src="https://github.com/user-attachments/assets/16fd7447-9ced-4dca-9bfc-404fe4d57081" />

<img width="1512" height="982" alt="Screenshot 2026-07-19 at 6 04 32 PM" src="https://github.com/user-attachments/assets/a1a2f652-9e8e-48a2-82dd-180d03ff6d95" />

<img width="1512" height="982" alt="Screenshot 2026-07-19 at 6 04 56 PM" src="https://github.com/user-attachments/assets/dbb5ae3f-c9c0-4450-8696-a4f969bf0153" />


## How to Run

```bash
git clone https://github.com/gokul-debugger/telecom-customer-churn-prediction.git
cd telecom-customer-churn-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Then open the notebooks in Jupyter and run them in order (01 through 05), or launch the Streamlit dashboard directly with `streamlit run app/app.py`.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## Limitations

- The IBM dataset is fictional sample data, not live telecom customer data.
- Churn relationships may differ across companies, countries, and time periods.
- Retention-value calculations depend on simplified business assumptions.
- Model probabilities should be monitored and recalibrated before real deployment.
- The project supports retention decisions but does not establish why an individual customer churned.

## Future Improvements

- Add probability calibration comparison
- Add SHAP explanations
- Estimate customer lifetime value
- Add uplift modeling for treatment targeting
- Monitor feature and prediction drift
- Connect the dashboard to a customer database or CRM

## Author

Gokul  
GitHub: [gokul-debugger](https://github.com/gokul-debugger)
