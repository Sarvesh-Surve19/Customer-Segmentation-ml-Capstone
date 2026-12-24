"""Train baseline and tuned classifiers without preprocessing leakage."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from data_preprocessing import RANDOM_STATE, load_dataset, split_dataset

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def build_baselines():
    return {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))]),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=5),
        "Random Forest": RandomForestClassifier(n_estimators=400, random_state=RANDOM_STATE, class_weight="balanced"),
        "SVM": Pipeline([("scaler", StandardScaler()), ("model", SVC(probability=True, random_state=RANDOM_STATE))]),
        "KNN": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())]),
    }


def tune_models(X_train, y_train):
    specs = {
        "Logistic Regression": (build_baselines()["Logistic Regression"], {"model__C": [0.1, 1, 10]}),
        "Decision Tree": (build_baselines()["Decision Tree"], {"max_depth": [3, 5, 7, None], "min_samples_leaf": [1, 2, 4]}),
        "Random Forest": (build_baselines()["Random Forest"], {"n_estimators": [300, 500], "max_depth": [None, 8, 15], "min_samples_leaf": [1, 2]}),
        "SVM": (build_baselines()["SVM"], {"model__C": [0.5, 1, 2, 10], "model__gamma": ["scale", "auto"]}),
        "KNN": (build_baselines()["KNN"], {"model__n_neighbors": [3, 5, 7, 11], "model__weights": ["uniform", "distance"]}),
    }
    tuned = {}
    cv_scores = {}
    for name, (estimator, grid) in specs.items():
        search = GridSearchCV(estimator, grid, scoring="recall", cv=CV, n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        tuned[name] = search.best_estimator_
        cv_scores[name] = {"best_cv_malignant_recall": float(search.best_score_), "best_params": search.best_params_}
        joblib.dump(search.best_estimator_, MODEL_DIR / f"{name.lower().replace(' ', '_')}_tuned.joblib")
    (MODEL_DIR / "tuning_summary.json").write_text(json.dumps(cv_scores, indent=2, default=str))
    return tuned, cv_scores


def train_all():
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    baselines = build_baselines()
    for model in baselines.values():
        model.fit(X_train, y_train)
    tuned, tuning = tune_models(X_train, y_train)
    return X_train, X_test, y_train, y_test, baselines, tuned, tuning


if __name__ == "__main__":
    train_all()
    print("Trained baseline and tuned models.")
