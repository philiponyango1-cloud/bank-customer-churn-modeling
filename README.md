Bank Customer Churn Modeling & Automated Pipeline

An end-to-end machine learning pipeline that identifies key drivers of retail banking attrition and predicts high-risk customers using a balanced Random Forest classifier.

Business Objective

Acquiring new banking customers costs significantly more than retaining existing ones. This project models customer behavior across demographics, account balances, product holdings, and engagement status to flag churn risk early and guide targeted retention campaigns.

Pipeline Architecture

This repository uses GitHub Actions (.github/workflows/run_churn_pipeline.yml) to automate data preparation, model training, and visual reporting on every push to main:
1. Data Generation & Cleaning (src/01_generate_and_clean_churn.py):
	• Simulates 10,000 retail banking customer records modeled on realistic attrition drivers.
	• Injects and cleans missing values via median imputation and removes non-predictive identifiers (CustomerId), outputting data/cleaned_bank_churn.csv.
2. Modeling & Visualization (src/02_train_and_visualize_churn.py):
	• One-hot encodes categorical features (Geography, Gender) and splits data using stratified sampling (80/20).
	• Trains a class-balanced RandomForestClassifier (n_estimators=150, max_depth=8) to handle churn class imbalance.
	• Evaluates model discrimination via ROC-AUC and exports a side-by-side Feature Importance and ROC Curve chart to outputs/churn_model_evaluation.png.

Key Insights

• Age & Account Activity: Older customers and inactive members show substantially higher attrition risk, making re-engagement outreach critical.
• Product Depth: Customers holding two core banking products exhibit the lowest churn rates, while single-product and over-bundled (3+ products) accounts carry elevated risk.
• Regional & Balance Dynamics: High-balance accounts and specific regional segments require tailored relationship management to prevent defection.

Repository Structure

Show Code

How to Run Locally

bash
pip install numpy pandas scikit-learn matplotlib
python src/01_generate_and_clean_churn.py
python src/02_train_and_visualize_churn.py
Use code with caution.
