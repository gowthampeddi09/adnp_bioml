"""
ADNP BioML — Unified Model Trainer
=====================================
Train, evaluate, and compare multiple ML models for ADNP mutation classification.

DESIGN PHILOSOPHY:
Every model follows the same interface: fit(X, y) → predict(X) → predict_proba(X).
This allows us to benchmark 9 models with the SAME evaluation code.

YOUR NOTEBOOK FIX:
Your SVM attempt failed because all labels were 0 (you labeled everything
as "not containing the pattern"). Our dataset has REAL labels from ClinVar:
1 = pathogenic, 0 = benign. This makes proper classification possible.

Your Isolation Forest was used incorrectly — you ran it on raw FASTA lines
(including headers). We use it as an UNSUPERVISED baseline on proper
protein features, then compare against supervised models.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix,
    brier_score_loss,
    classification_report,
)

from src.common.config import get_config
from src.common.logging import get_logger

logger = get_logger(__name__)


def create_model(model_name: str, **kwargs) -> Any:
    """
    Factory function to create a model by name.

    Args:
        model_name: One of the supported model names.
        **kwargs: Additional model parameters.

    Returns:
        Sklearn-compatible model instance.
    """
    if model_name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
            **kwargs,
        )

    elif model_name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            **kwargs,
        )

    elif model_name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            **kwargs,
        )

    elif model_name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=200,
            max_depth=-1,
            learning_rate=0.1,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
            **kwargs,
        )

    elif model_name == "svm":
        from sklearn.svm import SVC
        return SVC(
            kernel="rbf",
            probability=True,  # Enable predict_proba
            class_weight="balanced",
            random_state=42,
            **kwargs,
        )

    elif model_name == "isolation_forest":
        from sklearn.ensemble import IsolationForest
        return IsolationForest(
            contamination=0.3,  # Expected fraction of anomalies
            random_state=42,
            n_jobs=-1,
            **kwargs,
        )

    else:
        raise ValueError(
            f"Unknown model: '{model_name}'. "
            f"Supported: logistic_regression, random_forest, xgboost, "
            f"lightgbm, svm, isolation_forest"
        )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics.

    Args:
        y_true: True labels (0 or 1).
        y_pred: Predicted labels (0 or 1).
        y_proba: Predicted probabilities for class 1 (optional).

    Returns:
        Dictionary of metric names to values.
    """
    metrics: Dict[str, float] = {}

    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["precision_macro"] = precision_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["recall_macro"] = recall_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["f1_weighted"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    metrics["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["mcc"] = matthews_corrcoef(y_true, y_pred)

    # Sensitivity and Specificity
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        metrics["sensitivity"] = 0.0
        metrics["specificity"] = 0.0

    # Probabilistic metrics (need predict_proba)
    if y_proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics["roc_auc"] = 0.0
        try:
            metrics["pr_auc"] = average_precision_score(y_true, y_proba)
        except ValueError:
            metrics["pr_auc"] = 0.0
        metrics["brier_score"] = brier_score_loss(y_true, y_proba)

    return metrics


def cross_validate_model(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    use_smote: bool = True,
) -> Dict[str, Any]:
    """
    Run stratified k-fold cross-validation for a single model.

    Args:
        model_name: Name of the model to evaluate.
        X: Feature matrix (n_samples, n_features).
        y: Label array (n_samples,).
        n_folds: Number of CV folds.
        use_smote: Whether to apply SMOTE oversampling.

    Returns:
        Dictionary with fold-wise metrics and aggregated results.
    """
    cfg = get_config()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cfg.project.seed)

    fold_metrics: List[Dict[str, float]] = []
    all_y_true = []
    all_y_pred = []
    all_y_proba = []

    logger.info("Cross-validating %s (%d folds, SMOTE=%s)...", model_name, n_folds, use_smote)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Handle class imbalance
        if use_smote and len(np.unique(y_train)) > 1:
            try:
                from imblearn.over_sampling import SMOTE
                smote = SMOTE(
                    random_state=cfg.project.seed,
                    k_neighbors=min(cfg.training.smote_k_neighbors, sum(y_train == 1) - 1),
                )
                X_train_scaled, y_train = smote.fit_resample(X_train_scaled, y_train)
            except Exception as e:
                logger.warning("SMOTE failed (fold %d): %s. Using original data.", fold, e)

        # Special handling for Isolation Forest (unsupervised)
        if model_name == "isolation_forest":
            model = create_model(model_name)
            model.fit(X_train_scaled)
            y_pred_raw = model.predict(X_val_scaled)
            # IsolationForest: -1 = anomaly, 1 = normal
            # Map: -1 → 1 (pathogenic), 1 → 0 (benign)
            y_pred = np.where(y_pred_raw == -1, 1, 0)
            y_proba = None
        else:
            model = create_model(model_name)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_val_scaled)
            y_proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_val_scaled)
                y_proba = proba[:, 1] if proba.shape[1] == 2 else proba[:, 0]

        # Compute metrics
        metrics = compute_metrics(y_val, y_pred, y_proba)
        fold_metrics.append(metrics)
        all_y_true.extend(y_val)
        all_y_pred.extend(y_pred)
        if y_proba is not None:
            all_y_proba.extend(y_proba)

        logger.info(
            "  Fold %d: F1=%.3f, MCC=%.3f, Acc=%.3f",
            fold + 1, metrics["f1_weighted"], metrics["mcc"], metrics["accuracy"],
        )

    # Aggregate results
    aggregated = {}
    for metric_name in fold_metrics[0].keys():
        values = [fm[metric_name] for fm in fold_metrics]
        aggregated[metric_name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "values": values,
        }

    # Overall metrics
    overall_metrics = compute_metrics(
        np.array(all_y_true),
        np.array(all_y_pred),
        np.array(all_y_proba) if all_y_proba else None,
    )

    result = {
        "model_name": model_name,
        "n_folds": n_folds,
        "fold_metrics": fold_metrics,
        "aggregated": aggregated,
        "overall": overall_metrics,
        "confusion_matrix": confusion_matrix(all_y_true, all_y_pred).tolist(),
    }

    logger.info(
        "  %s OVERALL: F1=%.3f±%.3f, MCC=%.3f±%.3f, AUC=%.3f±%.3f",
        model_name,
        aggregated["f1_weighted"]["mean"], aggregated["f1_weighted"]["std"],
        aggregated["mcc"]["mean"], aggregated["mcc"]["std"],
        aggregated.get("roc_auc", {}).get("mean", 0),
        aggregated.get("roc_auc", {}).get("std", 0),
    )

    return result


def benchmark_all_models(
    X: np.ndarray,
    y: np.ndarray,
    model_names: Optional[List[str]] = None,
    n_folds: int = 5,
    output_dir: Optional[str] = None,
) -> pd.DataFrame:
    """
    Benchmark all models and produce a comparison table.

    Args:
        X: Feature matrix.
        y: Label array.
        model_names: List of model names to benchmark.
        n_folds: Number of CV folds.
        output_dir: Directory to save results.

    Returns:
        DataFrame with model comparison.
    """
    cfg = get_config()
    if model_names is None:
        model_names = [m for m in cfg.training.models if m not in ("cnn", "bilstm")]

    results = []
    all_results = {}

    for model_name in model_names:
        logger.info("=" * 60)
        logger.info("Benchmarking: %s", model_name)
        logger.info("=" * 60)

        try:
            result = cross_validate_model(model_name, X, y, n_folds=n_folds)
            results.append({
                "Model": model_name,
                **{k: f"{v['mean']:.3f}±{v['std']:.3f}"
                   for k, v in result["aggregated"].items()},
            })
            all_results[model_name] = result
        except Exception as e:
            logger.error("Failed to benchmark %s: %s", model_name, e)
            results.append({"Model": model_name, "error": str(e)})

    comparison_df = pd.DataFrame(results)

    # Save results
    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(out_path / "model_comparison.csv", index=False)
        with open(out_path / "full_results.json", "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        logger.info("Results saved to %s", out_path)

    return comparison_df


def train_final_model(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    save_path: Optional[str] = None,
) -> Tuple[Any, StandardScaler]:
    """
    Train a final model on ALL data for deployment.

    Args:
        model_name: Model to train.
        X: Full feature matrix.
        y: Full label array.
        save_path: Path to save the trained model.

    Returns:
        Tuple of (trained_model, fitted_scaler).
    """
    cfg = get_config()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Apply SMOTE
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=cfg.project.seed)
        X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
    except Exception:
        X_resampled, y_resampled = X_scaled, y

    model = create_model(model_name)
    model.fit(X_resampled, y_resampled)

    logger.info("Final model trained: %s on %d samples", model_name, len(X))

    if save_path:
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        with open(save_dir / f"{model_name}_model.pkl", "wb") as f:
            pickle.dump(model, f)
        with open(save_dir / f"{model_name}_scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)
        logger.info("Model saved to %s", save_dir)

    return model, scaler
