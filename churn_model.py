"""
Customer Churn Prediction - Machine Learning Model
===================================================
Sample / demo project built on a synthetic telecom dataset.

Pipeline:
  1. Generate a realistic sample churn dataset (seed = 42, 2,000 customers)
  2. Preprocess: one-hot encode categories, scale numeric features
  3. Train and compare Logistic Regression vs Random Forest (80/20 split)
  4. Evaluate the better model (accuracy, precision, recall, F1, confusion matrix)
  5. Save the trained model, a results file, and a portfolio dashboard image

Run:
  python churn_model.py

Outputs:
  data.csv            - the sample dataset
  model.pkl           - the trained best model (full sklearn pipeline)
  results.txt         - real metrics from this run
  portfolio_image.png - dashboard image for portfolio / Fiverr gallery
"""

import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
N_ROWS = 2000
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------------
# 1. Generate the sample dataset
# ----------------------------------------------------------------------------
# NOTE: This is synthetic SAMPLE data created for demonstration. The churn
# label is generated from a plausible rule (short tenure, month-to-month
# contract, high charges and many support calls all raise churn risk),
# plus random noise so the problem is realistic but not trivially separable.

tenure = rng.integers(1, 73, size=N_ROWS)                       # months with company
contract = rng.choice(
    ["Month-to-month", "One year", "Two year"], size=N_ROWS, p=[0.55, 0.25, 0.20]
)
internet = rng.choice(
    ["Fiber optic", "DSL", "No internet"], size=N_ROWS, p=[0.45, 0.35, 0.20]
)
monthly_charges = np.round(rng.normal(70, 25, size=N_ROWS).clip(20, 120), 2)
support_calls = rng.poisson(1.2, size=N_ROWS).clip(0, 6)         # calls to support
paperless = rng.integers(0, 2, size=N_ROWS)                      # paperless billing
senior = rng.integers(0, 2, size=N_ROWS)                         # senior citizen
total_charges = np.round(monthly_charges * tenure * rng.uniform(0.9, 1.1, N_ROWS), 2)

# Latent churn score -> probability -> label
score = (
    -2.4
    + 2.00 * (contract == "Month-to-month")
    + 0.80 * (contract == "One year")
    + 1.10 * (internet == "Fiber optic")
    + 0.045 * (monthly_charges - 70)
    - 0.055 * tenure
    + 0.60 * support_calls
    + 0.35 * paperless
    + 0.20 * senior
    + rng.normal(0, 0.30, size=N_ROWS)                           # noise
)
# SIGNAL_SHARPNESS > 1 widens the gap between low-risk and high-risk customer
# segments, so the resulting labels are learnable but still noisy.
SIGNAL_SHARPNESS = 1.8
churn_prob = 1 / (1 + np.exp(-SIGNAL_SHARPNESS * score))
churn = (rng.random(N_ROWS) < churn_prob).astype(int)

df = pd.DataFrame(
    {
        "tenure_months": tenure,
        "contract_type": contract,
        "internet_service": internet,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "support_calls": support_calls,
        "paperless_billing": paperless,
        "senior_citizen": senior,
        "churn": churn,
    }
)
df.to_csv("data.csv", index=False)
print(f"Dataset saved: data.csv  ({len(df)} rows, churn rate = {df['churn'].mean():.1%})")

# ----------------------------------------------------------------------------
# 2. Split + preprocessing
# ----------------------------------------------------------------------------
X = df.drop(columns=["churn"])
y = df["churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)

numeric_features = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
categorical_features = ["contract_type", "internet_service"]
binary_features = ["paperless_billing", "senior_citizen"]

preprocess = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("bin", "passthrough", binary_features),
    ]
)

# ----------------------------------------------------------------------------
# 3. Train and compare two models
# ----------------------------------------------------------------------------
candidates = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=SEED, n_jobs=-1
    ),
}

results = {}
fitted = {}
for name, model in candidates.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results[name] = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "confusion_matrix": confusion_matrix(y_test, pred),
        "predictions": pred,
    }
    fitted[name] = pipe
    r = results[name]
    print(f"{name:20s} acc={r['accuracy']:.4f}  P={r['precision']:.4f}  "
          f"R={r['recall']:.4f}  F1={r['f1']:.4f}")

best_name = max(results, key=lambda n: results[n]["f1"])
best = results[best_name]
print(f"\nBest model (by F1): {best_name}")

# ----------------------------------------------------------------------------
# 4. Save model + results file
# ----------------------------------------------------------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(fitted[best_name], f)

lines = [
    "Customer Churn Prediction - Results",
    "===================================",
    "Sample/demo project on a synthetic telecom dataset (seed = 42).",
    f"Dataset: {N_ROWS} customers | Train/test split: 80/20 (test = {len(y_test)} rows)",
    f"Churn rate in full dataset: {df['churn'].mean():.1%}",
    "",
    "Model comparison (test set):",
]
for name, r in results.items():
    lines.append(
        f"  {name:20s} accuracy={r['accuracy']:.4f}  precision={r['precision']:.4f}  "
        f"recall={r['recall']:.4f}  F1={r['f1']:.4f}"
    )
lines += [
    "",
    f"Best model: {best_name} (selected by F1 score)",
    f"  Accuracy : {best['accuracy']:.4f}",
    f"  Precision: {best['precision']:.4f}",
    f"  Recall   : {best['recall']:.4f}",
    f"  F1 score : {best['f1']:.4f}",
    "",
    "Confusion matrix (best model, test set):",
    f"  True negatives : {best['confusion_matrix'][0, 0]}",
    f"  False positives: {best['confusion_matrix'][0, 1]}",
    f"  False negatives: {best['confusion_matrix'][1, 0]}",
    f"  True positives : {best['confusion_matrix'][1, 1]}",
]
with open("results.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("Saved: model.pkl, results.txt")

# ----------------------------------------------------------------------------
# 5. Portfolio dashboard image
# ----------------------------------------------------------------------------
# Feature importance: from the Random Forest (interpretable, model-agnostic
# choice for the chart). If Random Forest is also the best model this is its
# own importance; otherwise it is shown as a driver analysis.
rf_pipe = fitted["Random Forest"]
feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
importances = rf_pipe.named_steps["model"].feature_importances_


def pretty_name(raw: str) -> str:
    """Turn a pipeline feature name into a short, readable chart label."""
    name = raw.split("__", 1)[-1]
    if name.startswith("contract_type_"):
        return "Contract: " + name.replace("contract_type_", "")
    if name.startswith("internet_service_"):
        return "Internet: " + name.replace("internet_service_", "")
    return name.replace("_", " ").capitalize()


pretty = (
    pd.Series(importances, index=[pretty_name(n) for n in feature_names])
    .groupby(level=0).sum()
    .sort_values(ascending=True)
)

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cccccc"})
fig = plt.figure(figsize=(16, 10), facecolor="white")
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.42, wspace=0.30,
                      left=0.155, right=0.97, top=0.825, bottom=0.08)

fig.suptitle("Customer Churn Prediction - Machine Learning Model",
             fontsize=24, fontweight="bold", color="#0f2a43", y=0.975)
fig.text(0.5, 0.912,
         f"Best model: {best_name}  |  Accuracy {best['accuracy']:.1%}  |  "
         f"Precision {best['precision']:.1%}  |  Recall {best['recall']:.1%}  |  "
         f"F1 {best['f1']:.1%}   (held-out test set, n={len(y_test)})",
         ha="center", fontsize=13.5, color="#33526e")

# Panel 1 - model comparison (F1)
ax1 = fig.add_subplot(gs[0, 0])
names = list(results.keys())
f1s = [results[n]["f1"] for n in names]
accs = [results[n]["accuracy"] for n in names]
x = np.arange(len(names))
w = 0.38
b1 = ax1.bar(x - w / 2, f1s, w, label="F1 score", color="#1a6d7a")
b2 = ax1.bar(x + w / 2, accs, w, label="Accuracy", color="#f2a541")
ax1.bar_label(b1, fmt="%.2f", padding=3, fontsize=11)
ax1.bar_label(b2, fmt="%.2f", padding=3, fontsize=11)
ax1.set_xticks(x, names, fontsize=11.5)
ax1.set_ylim(0, 1.08)
ax1.set_title("Model comparison", fontsize=14, fontweight="bold", color="#0f2a43")
ax1.legend(frameon=False, fontsize=10.5)
ax1.grid(axis="y", color="#e6e6e6")
ax1.set_axisbelow(True)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)

# Panel 2 - confusion matrix of the best model
ax2 = fig.add_subplot(gs[0, 1])
cm = best["confusion_matrix"]
im = ax2.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
for i in range(2):
    for j in range(2):
        ax2.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=17,
                 fontweight="bold",
                 color="white" if cm[i, j] > cm.max() * 0.55 else "#0f2a43")
ax2.set_xticks([0, 1], ["Stayed", "Churned"], fontsize=11.5)
ax2.set_yticks([0, 1], ["Stayed", "Churned"], fontsize=11.5)
ax2.set_xlabel("Predicted", fontsize=11.5)
ax2.set_ylabel("Actual", fontsize=11.5)
ax2.set_title(f"Confusion matrix - {best_name}", fontsize=14,
              fontweight="bold", color="#0f2a43")
ax2.tick_params(length=0)

# Panel 3 - feature importance (full width)
ax3 = fig.add_subplot(gs[1, :])
bars = ax3.barh(pretty.index, pretty.values, color="#1a6d7a", height=0.62)
ax3.bar_label(bars, fmt="%.2f", padding=4, fontsize=11)
ax3.set_xlim(0, pretty.values.max() * 1.18)
ax3.set_title("What drives churn? - feature importance (Random Forest)",
              fontsize=14, fontweight="bold", color="#0f2a43")
ax3.tick_params(labelsize=11.5)
ax3.grid(axis="x", color="#e6e6e6")
ax3.set_axisbelow(True)
for s in ("top", "right"):
    ax3.spines[s].set_visible(False)

fig.text(0.5, 0.018, "Sample demo project - synthetic telecom dataset (2,000 customers, seed 42)",
         ha="center", fontsize=10.5, color="#7a8a99")

fig.savefig("portfolio_image.png", dpi=100, facecolor="white")
print("Saved: portfolio_image.png")
