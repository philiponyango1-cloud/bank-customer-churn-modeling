import os
import numpy as np
import pandas as pd

def main():
    np.random.seed(42)
    n_samples = 10000

    # 1. Generate synthetic bank customer data
    data = {
        "CustomerId": np.arange(15600000, 15600000 + n_samples),
        "CreditScore": np.random.normal(650, 96, n_samples).clip(350, 850).astype(int),
        "Geography": np.random.choice(["France", "Spain", "Germany"], n_samples, p=[0.50, 0.25, 0.25]),
        "Gender": np.random.choice(["Male", "Female"], n_samples, p=[0.54, 0.46]),
        "Age": np.random.normal(39, 10, n_samples).clip(18, 92).astype(int),
        "Tenure": np.random.randint(0, 11, n_samples),
        "Balance": np.where(
            np.random.rand(n_samples) < 0.36,
            0.0,
            np.random.normal(119000, 30000, n_samples).clip(1000, 250000)
        ).round(2),
        "NumOfProducts": np.random.choice([1, 2, 3, 4], n_samples, p=[0.50, 0.46, 0.03, 0.01]),
        "HasCrCard": np.random.choice([0, 1], n_samples, p=[0.30, 0.70]),
        "IsActiveMember": np.random.choice([0, 1], n_samples, p=[0.48, 0.52]),
        "EstimatedSalary": np.random.uniform(11000, 200000, n_samples).round(2)
    }

    df = pd.DataFrame(data)

    # Create realistic churn probability based on known banking drivers
    logit = (
        -3.5
        + 0.06 * (df["Age"] - 35)
        + 0.75 * (df["Geography"] == "Germany").astype(int)
        - 0.85 * df["IsActiveMember"]
        + 0.000004 * df["Balance"]
        + np.where(df["NumOfProducts"] >= 3, 1.8, np.where(df["NumOfProducts"] == 2, -0.6, 0.0))
    )
    prob = 1 / (1 + np.exp(-logit))
    df["Exited"] = (np.random.rand(n_samples) < prob).astype(int)

    # 2. Inject realistic missing values to demonstrate data cleaning
    df.loc[df.sample(frac=0.02, random_state=1).index, "CreditScore"] = np.nan
    df.loc[df.sample(frac=0.015, random_state=2).index, "Age"] = np.nan

    # 3. Clean data: impute missing numeric values with median
    df["CreditScore"] = df["CreditScore"].fillna(df["CreditScore"].median()).astype(int)
    df["Age"] = df["Age"].fillna(df["Age"].median()).astype(int)

    # Drop identifier column not useful for modeling
    df_clean = df.drop(columns=["CustomerId"])

    # 4. Save cleaned dataset
    os.makedirs("data", exist_ok=True)
    output_path = "data/cleaned_bank_churn.csv"
    df_clean.to_csv(output_path, index=False)
    print(f"Saved cleaned dataset to {output_path} with shape {df_clean.shape}")

if __name__ == "__main__":
    main()
