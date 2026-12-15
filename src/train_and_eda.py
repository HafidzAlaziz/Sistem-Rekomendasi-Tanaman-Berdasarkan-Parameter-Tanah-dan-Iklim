"""EDA and baseline model training pipeline for Crop Recommendation (UTS)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "Crop_recommendation.csv"
FIG_DIR = ROOT_DIR / "hasil" / "figures"
OUT_DIR = ROOT_DIR / "hasil"

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COL = "label"
RANDOM_STATE = 42


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_eda(df: pd.DataFrame) -> dict:
    """Compute EDA statistics and generate EDA figures."""
    eda_info = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "features": FEATURE_COLS,
        "n_classes": int(df[TARGET_COL].nunique()),
        "classes": sorted(df[TARGET_COL].unique().tolist()),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": df[TARGET_COL].value_counts().sort_index().to_dict(),
        "describe": df[FEATURE_COLS].describe().round(4).to_dict(),
    }

    # 1. Class distribution plot
    counts = df[TARGET_COL].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(counts.index, counts.values, color="#2e7d32", edgecolor="#1b5e20")
    ax.set_title("Distribusi Kelas Tanaman (Crop Recommendation Dataset)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Jumlah Sampel")
    ax.set_ylabel("Jenis Tanaman (label)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for i, v in enumerate(counts.values):
        ax.text(v + 1.5, i, str(v), va="center", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Feature histograms
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes_flat = axes.flatten()
    for idx, col in enumerate(FEATURE_COLS):
        ax = axes_flat[idx]
        ax.hist(df[col], bins=25, color="#1976d2", edgecolor="white", alpha=0.85)
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_ylabel("Frekuensi")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes_flat[-1].axis("off")
    fig.suptitle("Distribusi Fitur Numerik Dataset", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_feature_distributions.png", dpi=150)
    plt.close(fig)

    # 3. Correlation heatmap
    corr = df[FEATURE_COLS].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURE_COLS)))
    ax.set_yticks(range(len(FEATURE_COLS)))
    ax.set_xticklabels(FEATURE_COLS, rotation=35, ha="right")
    ax.set_yticklabels(FEATURE_COLS)
    for i in range(len(FEATURE_COLS)):
        for j in range(len(FEATURE_COLS)):
            val = corr.values[i, j]
            color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Matriks Korelasi Antar Fitur", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    return eda_info


def train_and_evaluate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Train Decision Tree, Random Forest, and kNN; evaluate and save plots."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "kNN (k=5, Scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    reports = {}
    cms = {}

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

        rows.append({
            "Model": name,
            "CV_Accuracy_Mean": round(float(cv_scores.mean()), 4),
            "CV_Accuracy_Std": round(float(cv_scores.std()), 4),
            "Test_Accuracy": round(float(acc), 4),
            "Precision_Macro": round(float(prec_macro), 4),
            "Recall_Macro": round(float(rec_macro), 4),
            "F1_Macro": round(float(f1_macro), 4),
        })
        reports[name] = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        cms[name] = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))

    results_df = pd.DataFrame(rows).sort_values("Test_Accuracy", ascending=False).reset_index(drop=True)
    results_df.to_csv(OUT_DIR / "metrics_summary.csv", index=False)

    # 4. Model comparison bar chart
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(results_df))
    width = 0.25
    ax.bar(x - width, results_df["Test_Accuracy"] * 100, width, label="Test Accuracy (%)", color="#1565c0")
    ax.bar(x, results_df["CV_Accuracy_Mean"] * 100, width, label="5-Fold CV Accuracy (%)", color="#2e7d32")
    ax.bar(x + width, results_df["F1_Macro"] * 100, width, label="F1-Score Macro (%)", color="#ef6c00")
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"])
    ax.set_ylim(85, 101)
    ax.set_ylabel("Skor (%)")
    ax.set_title("Perbandingan Performa Model Klasifikasi (UTS)", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar_group in ax.containers:
        ax.bar_label(bar_group, fmt="%.2f", fontsize=8, padding=2)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_model_comparison.png", dpi=150)
    plt.close(fig)

    # 5. Confusion matrix for best model
    best_name = results_df.iloc[0]["Model"]
    best_cm = cms[best_name]
    labels = sorted(y.unique())
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(best_cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix - {best_name} (Test Set, n={len(y_test)})", fontsize=12, fontweight="bold")
    thresh = best_cm.max() / 2.0
    for i in range(best_cm.shape[0]):
        for j in range(best_cm.shape[1]):
            val = best_cm[i, j]
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_confusion_matrix_best.png", dpi=150)
    plt.close(fig)

    # 6. Feature importance from Random Forest
    rf_model = models["Random Forest"]
    importances = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(importances.index, importances.values, color="#6a1b9a")
    ax.set_title("Feature Importance - Random Forest", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for i, v in enumerate(importances.values):
        ax.text(v + 0.004, i, f"{v:.4f}", va="center", fontsize=9)
    ax.set_xlim(0, importances.max() * 1.18)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_feature_importance_rf.png", dpi=150)
    plt.close(fig)

    extra = {
        "split": {"train_size": int(len(X_train)), "test_size": int(len(X_test)), "test_ratio": 0.2},
        "best_model": best_name,
        "rf_feature_importances": {k: round(float(v), 4) for k, v in importances.sort_values(ascending=False).items()},
        "reports": reports,
    }
    return results_df, extra


def main() -> None:
    ensure_dirs()
    df = pd.read_csv(DATA_PATH)
    eda_info = run_eda(df)
    results_df, extra = train_and_evaluate(df)

    summary = {
        "eda": eda_info,
        "metrics": results_df.to_dict(orient="records"),
        "details": extra,
    }
    with open(OUT_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== EDA SUMMARY ===")
    print(f"Rows: {eda_info['n_rows']}, Cols: {eda_info['n_cols']}, Classes: {eda_info['n_classes']}")
    print(f"Missing values total: {sum(eda_info['missing_values'].values())}, Duplicates: {eda_info['duplicate_rows']}")
    print("\n=== MODEL COMPARISON (80/20 Stratified Split, 5-Fold CV) ===")
    print(results_df.to_string(index=False))
    print("\n=== RF FEATURE IMPORTANCE ===")
    for k, v in extra["rf_feature_importances"].items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
