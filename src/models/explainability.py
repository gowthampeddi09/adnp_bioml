"""
ADNP BioML — Model Explainability
====================================
Make ML predictions interpretable for biomedical researchers.

WHY EXPLAINABILITY IS NON-NEGOTIABLE:
In clinical bioinformatics, "the model says pathogenic" is NOT enough.
A clinician/researcher needs to know WHY:
1. Which features drove the prediction?
2. Does the explanation make biological sense?
3. Is the model learning biology or data artifacts?

SHAP (SHapley Additive exPlanations):
Uses game theory to assign each feature a contribution to the prediction.
SHAP values satisfy three important properties:
1. LOCAL ACCURACY: Sum of SHAP values = model output (exact decomposition)
2. CONSISTENCY: If a feature's contribution increases in a new model,
   its SHAP value also increases (no contradictions)
3. MISSINGNESS: Features with no effect get SHAP value = 0
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt

from src.common.config import get_config
from src.common.logging import get_logger

logger = get_logger(__name__)


def compute_shap_values(
    model: Any,
    X: np.ndarray,
    feature_names: List[str],
    max_samples: int = 100,
) -> Any:
    """
    Compute SHAP values for model predictions.

    Args:
        model: Trained sklearn-compatible model.
        X: Feature matrix.
        feature_names: Names of features.
        max_samples: Max samples for SHAP computation.

    Returns:
        SHAP Explanation object.
    """
    import shap

    logger.info("Computing SHAP values for %d samples...", min(len(X), max_samples))

    X_subset = X[:max_samples]

    # Choose SHAP explainer based on model type
    model_type = type(model).__name__

    if model_type in ("RandomForestClassifier", "LGBMClassifier"):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_subset)
        # For binary classification, we want the class 1 SHAP values
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    else:
        explainer = shap.KernelExplainer(
            model.predict_proba if hasattr(model, "predict_proba") else model.predict,
            shap.sample(X, min(50, len(X))),
        )
        shap_values = explainer.shap_values(X_subset)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
            shap_values = shap_values[:, :, 1]

    logger.info("SHAP values computed: shape %s", str(shap_values.shape))
    return shap_values, X_subset


def get_top_features(
    shap_values: np.ndarray,
    feature_names: List[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Get the top most important features by mean absolute SHAP value.

    Args:
        shap_values: SHAP value matrix.
        feature_names: Feature names.
        top_n: Number of top features.

    Returns:
        DataFrame with feature importance ranking.
    """
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    # Handle dimension mismatch
    n_features = min(len(mean_abs_shap), len(feature_names))
    names = feature_names[:n_features]
    values = mean_abs_shap[:n_features]

    df = pd.DataFrame({
        "feature": names,
        "mean_abs_shap": values,
    }).sort_values("mean_abs_shap", ascending=False).head(top_n)

    return df.reset_index(drop=True)


def plot_shap_summary(
    shap_values: np.ndarray,
    X: np.ndarray,
    feature_names: List[str],
    output_path: str,
    top_n: int = 20,
) -> Path:
    """
    Create a SHAP summary (beeswarm) plot.

    This plot shows:
    - Top features ranked by importance (y-axis)
    - SHAP value (x-axis) — positive = pushes toward pathogenic
    - Color = feature value (red = high, blue = low)

    A biologist reading this can see:
    "High hydrophobicity change (red) pushes toward pathogenic (positive SHAP)"

    Args:
        shap_values: SHAP value matrix.
        X: Feature matrix.
        feature_names: Feature names.
        output_path: Path to save the plot.
        top_n: Number of features to show.

    Returns:
        Path to saved plot.
    """
    import shap

    fig, ax = plt.subplots(figsize=(12, 8))

    n_features = min(shap_values.shape[1], len(feature_names))
    shap.summary_plot(
        shap_values[:, :n_features],
        X[:, :n_features],
        feature_names=feature_names[:n_features],
        max_display=top_n,
        show=False,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info("SHAP summary plot saved to %s", out_path)
    return out_path


def map_features_to_biology(
    top_features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Map feature names back to biological interpretations.

    This is WHERE ML MEETS BIOLOGY. Each feature name encodes
    biological meaning, and we translate it for researchers.

    Args:
        top_features: DataFrame from get_top_features().

    Returns:
        DataFrame with added biological interpretation column.
    """
    interpretations = []

    for _, row in top_features.iterrows():
        name = row["feature"]
        interp = _interpret_feature(name)
        interpretations.append(interp)

    top_features = top_features.copy()
    top_features["biological_interpretation"] = interpretations
    return top_features


def _interpret_feature(name: str) -> str:
    """Generate biological interpretation for a feature name."""
    # AAC features
    if name.startswith("AAC_"):
        aa = name.split("_")[1]
        aa_descriptions = {
            "C": "Cysteine — forms disulfide bonds and coordinates zinc in zinc fingers",
            "H": "Histidine — coordinates zinc in C2H2 zinc fingers; pH-sensitive charge",
            "K": "Lysine — positive charge; important for DNA binding; PTM target",
            "R": "Arginine — positive charge; critical for DNA/RNA binding",
            "P": "Proline — disrupts secondary structures; introduces backbone kinks",
            "G": "Glycine — smallest AA; allows backbone flexibility",
            "W": "Tryptophan — large aromatic; rare, often functionally important",
            "Y": "Tyrosine — aromatic; phosphorylation target; Y719* is key ADNP mutation",
        }
        return f"Amino acid frequency of {aa}: {aa_descriptions.get(aa, 'Standard amino acid')}"

    # DPC features
    elif name.startswith("DPC_"):
        dp = name.split("_")[1]
        return f"Dipeptide {dp[0]}-{dp[1]} frequency — captures local sequence context"

    # Physicochemical features
    elif name.startswith("PHYS_"):
        prop = name.replace("PHYS_", "")
        phys_descriptions = {
            "MW": "Molecular weight — truncation mutations drastically reduce this",
            "pI": "Isoelectric point — affects protein solubility and interactions",
            "GRAVY": "Hydropathy index — positive=hydrophobic (membrane), negative=hydrophilic (soluble)",
            "net_charge": "Net charge at pH 7.4 — affects DNA binding ability",
            "instability": "Instability index — >40 indicates unstable protein",
            "helix_prop": "Alpha-helix propensity — important for homeobox domain",
            "sheet_prop": "Beta-sheet propensity — important for structural stability",
        }
        return phys_descriptions.get(prop, f"Physicochemical property: {prop}")

    # Mutation features
    elif name.startswith("MUT_"):
        prop = name.replace("MUT_", "")
        mut_descriptions = {
            "norm_position": "Mutation position (normalized) — C-terminal mutations often more damaging in ADNP",
            "delta_hydrophobicity": "Change in hydrophobicity — large changes disrupt protein folding",
            "delta_charge": "Change in charge — charge reversals (e.g., K→D) are usually pathogenic",
            "delta_volume": "Change in side chain volume — large changes cause steric clashes or cavities",
            "in_zinc_finger": "Mutation in zinc finger domain — almost always pathogenic",
            "in_homeobox": "Mutation in homeobox domain — disrupts DNA binding/transcription factor activity",
            "in_nap_peptide": "Mutation in NAP peptide — may impair neuroprotective function",
            "is_truncation": "Nonsense mutation creating stop codon — causes protein truncation",
            "grantham_distance": "Biochemical distance between amino acids — higher = more radical substitution",
        }
        return mut_descriptions.get(prop, f"Mutation feature: {prop}")

    # ESM-2 embeddings
    elif name.startswith("ESM2_"):
        dim = name.split("_")[1]
        return f"ESM-2 embedding dimension {dim} — learned evolutionary/structural feature"

    return f"Feature: {name}"


def generate_explainability_report(
    model: Any,
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    output_dir: str,
) -> Dict[str, Any]:
    """
    Generate a complete explainability report.

    Args:
        model: Trained model.
        model_name: Model name.
        X: Feature matrix.
        y: Labels.
        feature_names: Feature names.
        output_dir: Output directory.

    Returns:
        Dictionary with report contents.
    """
    cfg = get_config()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    report = {"model_name": model_name}

    # 1. SHAP values
    try:
        shap_values, X_subset = compute_shap_values(
            model, X, feature_names,
            max_samples=cfg.explainability.shap.max_samples,
        )

        # 2. Top features
        top_features = get_top_features(
            shap_values, feature_names,
            top_n=cfg.explainability.shap.plot_top_features,
        )
        top_features = map_features_to_biology(top_features)
        top_features.to_csv(out_path / "top_features.csv", index=False)
        report["top_features"] = top_features.to_dict(orient="records")

        # 3. SHAP summary plot
        plot_shap_summary(
            shap_values, X_subset, feature_names,
            str(out_path / f"shap_summary_{model_name}.svg"),
            top_n=cfg.explainability.shap.plot_top_features,
        )
        report["shap_plot"] = str(out_path / f"shap_summary_{model_name}.svg")

    except Exception as e:
        logger.warning("SHAP analysis failed: %s", e)
        report["shap_error"] = str(e)

    # 4. Built-in feature importance (for tree models)
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        n_feats = min(len(importances), len(feature_names))
        imp_df = pd.DataFrame({
            "feature": feature_names[:n_feats],
            "importance": importances[:n_feats],
        }).sort_values("importance", ascending=False).head(20)
        imp_df.to_csv(out_path / "feature_importances.csv", index=False)
        report["feature_importances"] = imp_df.to_dict(orient="records")

    logger.info("Explainability report generated: %s", out_path)
    return report
