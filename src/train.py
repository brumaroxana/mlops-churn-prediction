"""Step 2 of the Azure ML pipeline: train candidate models, keep the best one.

Every candidate is logged to MLflow (Azure ML picks this up automatically, so
the runs, metrics and charts show up in Azure ML Studio). The best model by
ROC-AUC is saved as a single scikit-learn Pipeline (preprocessing + model) to
--model-output, together with metrics.json and model_info.json.
"""
import argparse
import json
import os
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET

# Only log to MLflow when a tracking server is configured (always the case in Azure ML).
USE_MLFLOW = bool(os.getenv("MLFLOW_TRACKING_URI") or os.getenv("AZUREML_RUN_ID"))
if USE_MLFLOW:
    import mlflow


def build_pipeline(model) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def candidates(seed: int) -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=seed, n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=4,
            class_weight="balanced", random_state=seed,
        ),
    }


def evaluate(pipe: Pipeline, X, y) -> dict:
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
    }


def log_confusion_matrix(pipe, X, y, name):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
    except ImportError:
        return
    cm = confusion_matrix(y, pipe.predict(X))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Stays", "Churns"])
    fig, ax = plt.subplots(figsize=(4, 4))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(name)
    mlflow.log_figure(fig, f"confusion_matrix_{name}.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Folder with train.csv and test.csv")
    parser.add_argument("--model-output", required=True, help="Folder to write the model to")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = pd.read_csv(os.path.join(args.data, "train.csv"))
    test = pd.read_csv(os.path.join(args.data, "test.csv"))
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    if USE_MLFLOW:
        mlflow.start_run()
        mlflow.log_params({"train_rows": len(train), "test_rows": len(test), "seed": args.seed})

    results, best_name, best_pipe = {}, None, None
    for name, model in candidates(args.seed).items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        results[name] = metrics
        print(f"{name:25s} {metrics}")
        if USE_MLFLOW:
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params({k: v for k, v in model.get_params().items()
                                   if isinstance(v, (int, float, str, bool))})
                mlflow.log_metrics(metrics)
                log_confusion_matrix(pipe, X_test, y_test, name)
        if best_name is None or metrics["roc_auc"] > results[best_name]["roc_auc"]:
            best_name, best_pipe = name, pipe

    print(f"Best model: {best_name} {results[best_name]}")

    os.makedirs(args.model_output, exist_ok=True)
    joblib.dump(best_pipe, os.path.join(args.model_output, "model.joblib"), compress=3)
    with open(os.path.join(args.model_output, "metrics.json"), "w") as f:
        json.dump({"best_model": best_name, "candidates": results}, f, indent=2)
    with open(os.path.join(args.model_output, "model_info.json"), "w") as f:
        json.dump(
            {
                "algorithm": best_name,
                "metrics": results[best_name],
                "features": FEATURES,
                "threshold": 0.5,
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "azureml_run_id": os.getenv("AZUREML_RUN_ID", "local"),
            },
            f,
            indent=2,
        )

    if USE_MLFLOW:
        mlflow.log_param("best_model", best_name)
        mlflow.log_metrics({f"best_{k}": v for k, v in results[best_name].items()})
        mlflow.end_run()


if __name__ == "__main__":
    main()
