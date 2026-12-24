"""Evaluate models and write reproducible tables and figures."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from train import train_all
from data_preprocessing import load_dataset

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "visualizations"
FIGURES.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")


def evaluate_model(name, model, X_test, y_test):
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision_malignant": precision_score(y_test, pred, zero_division=0),
        "recall_malignant": recall_score(y_test, pred, zero_division=0),
        "f1_malignant": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def create_eda(X, y):
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = y.map({0: "Benign", 1: "Malignant"}).value_counts().reindex(["Benign", "Malignant"])
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=["#4C78A8", "#E45756"], legend=False, ax=ax)
    ax.set(title="Target class distribution", xlabel="Diagnosis", ylabel="Number of records")
    fig.tight_layout(); fig.savefig(FIGURES / "class_distribution.png", dpi=180); plt.close(fig)

    missing = X.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4)); sns.barplot(x=missing.index, y=missing.values, color="#72B7B2", ax=ax)
    ax.set(title="Missing values by feature", xlabel="Feature", ylabel="Missing values"); ax.tick_params(axis="x", rotation=90)
    fig.tight_layout(); fig.savefig(FIGURES / "missing_values.png", dpi=180); plt.close(fig)

    top = X.assign(malignant=y).corr(numeric_only=True)["malignant"].drop("malignant").abs().nlargest(12).index.tolist()
    fig, ax = plt.subplots(figsize=(10, 8)); sns.heatmap(X[top].corr(), cmap="vlag", center=0, ax=ax)
    ax.set_title("Correlation heatmap: top target-associated features")
    fig.tight_layout(); fig.savefig(FIGURES / "correlation_heatmap.png", dpi=180); plt.close(fig)

    selected = top[:4]
    long = X[selected].assign(diagnosis=y.map({0: "Benign", 1: "Malignant"})).melt(id_vars="diagnosis", var_name="feature", value_name="value")
    fig, ax = plt.subplots(figsize=(11, 5)); sns.boxplot(data=long, x="feature", y="value", hue="diagnosis", ax=ax)
    ax.set(title="Feature distributions by diagnosis", xlabel="Feature", ylabel="Value"); ax.tick_params(axis="x", rotation=25)
    fig.tight_layout(); fig.savefig(FIGURES / "feature_boxplots.png", dpi=180); plt.close(fig)
    return top


def create_model_figures(models, X_test, y_test, results):
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in models.items():
        prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=.5); ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves on held-out test set")
    ax.legend(loc="lower right", fontsize=8); fig.tight_layout(); fig.savefig(FIGURES / "roc_curves.png", dpi=180); plt.close(fig)

    best = results.sort_values(["roc_auc", "recall_malignant"], ascending=False).iloc[0]["model"]
    cm = confusion_matrix(y_test, models[best].predict(X_test), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set(xlabel="Predicted label", ylabel="Actual label", title=f"Confusion matrix: {best}\nPositive class = malignant")
    fig.tight_layout(); fig.savefig(FIGURES / "best_confusion_matrix.png", dpi=180); plt.close(fig)
    return best


def run_evaluation():
    X, y = load_dataset(); X_train, X_test, y_train, y_test, baselines, tuned, tuning = train_all()
    baseline_rows = [evaluate_model(n, m, X_test, y_test) | {"stage": "baseline"} for n, m in baselines.items()]
    tuned_rows = [evaluate_model(n, m, X_test, y_test) | {"stage": "tuned"} for n, m in tuned.items()]
    results = pd.DataFrame(baseline_rows + tuned_rows)
    results.to_csv(RESULTS / "model_comparison.csv", index=False)
    create_eda(X, y)
    best = create_model_figures(tuned, X_test, y_test, results[results.stage == "tuned"])
    top = None
    best_model = tuned[best]
    if hasattr(best_model, "named_steps"):
        estimator = best_model.named_steps["model"]
        if hasattr(estimator, "coef_"):
            top = pd.Series(estimator.coef_[0], index=X.columns).abs().sort_values(ascending=False).head(12)
    elif hasattr(best_model, "feature_importances_"):
        top = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)
    if top is not None:
        fig, ax = plt.subplots(figsize=(8, 5)); top.sort_values().plot.barh(ax=ax, color="#F58518")
        ax.set(title=f"Top feature contributions: {best}", xlabel="Absolute coefficient / importance", ylabel="Feature")
        fig.tight_layout(); fig.savefig(FIGURES / "feature_importance.png", dpi=180); plt.close(fig)
    (RESULTS / "selected_model.json").write_text(json.dumps({"best_tuned_model_by_roc_auc": best, "top_features": list(top.index) if top is not None else []}, indent=2))
    return results, tuning, best


if __name__ == "__main__":
    result, _, best = run_evaluation(); print(result.to_string(index=False)); print(f"Selected model: {best}")
