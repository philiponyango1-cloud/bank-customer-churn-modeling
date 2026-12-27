import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, roc_curve

def main():
    # 1. Load cleaned data
    df = pd.read_csv("data/cleaned_bank_churn.csv")

    # 2. One-hot encode categorical columns
    df_encoded = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

    X = df_encoded.drop(columns=["Exited"])
    y = df_encoded["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Train Random Forest model
    model = RandomForestClassifier(
        n_estimators=150, max_depth=8, class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)

    # 4. Evaluate performance
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)

    print(f"ROC-AUC Score: {auc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # 5. Plot Feature Importance & ROC Curve side-by-side
    os.makedirs("outputs", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Feature Importance
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
    importances.plot(kind="barh", ax=axes[0], color="#2b5c8f")
    axes[0].set_title("Top Drivers of Bank Customer Churn")
    axes[0].set_xlabel("Relative Importance")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, color="#d95f02", lw=2, label=f"Random Forest (AUC = {auc:.2f})")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[1].set_title("ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    chart_path = "outputs/churn_model_evaluation.png"
    plt.savefig(chart_path, dpi=300)
    print(f"Saved evaluation visual to {chart_path}")

if __name__ == "__main__":
    main()
