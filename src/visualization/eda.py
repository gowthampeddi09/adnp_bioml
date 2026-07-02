"""
ADNP BioML — Exploratory Data Analysis (EDA)
==============================================
Generate publication-quality biological and statistical visualizations.

A billion-dollar product doesn't just output numbers; it tells a story
through data. This module generates the visualizations needed for
research papers, FDA submissions, or investor pitches.

VISUALIZATIONS GENERATED:
1. Label Distribution (Pathogenic vs Benign)
2. Mutation Hotspots (Distribution along the protein)
3. Domain Impact (Which domains are mutated most often)
4. Physicochemical property shifts (Wildtype vs Pathogenic vs Benign)
5. 2D Sequence embedding projection (PCA/t-SNE of ESM-2 embeddings)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive
import matplotlib.pyplot as plt
import seaborn as sns

from src.common.config import get_config
from src.common.logging import get_logger

logger = get_logger(__name__)

# Set publication-quality style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_context("paper", font_scale=1.5)

# Color palette: Pathogenic (Red), Benign (Blue), VUS (Gray)
COLORS = {
    1: "#d62728",      # Pathogenic (Red)
    0: "#1f77b4",      # Benign (Blue)
    "1": "#d62728",
    "0": "#1f77b4",
    "Pathogenic": "#d62728",
    "Benign": "#1f77b4",
    "VUS": "#7f7f7f",
    "WT": "#2ca02c",   # Wildtype (Green)
}


def plot_label_distribution(df: pd.DataFrame, output_dir: str) -> None:
    """Plot the distribution of clinical significance labels."""
    cfg = get_config()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    
    # Map binary labels to text if needed
    if "clinical_significance" in df.columns:
        col = "clinical_significance"
    else:
        col = "label"

    counts = df[col].value_counts()
    
    sns.barplot(
        x=counts.values, 
        y=counts.index, 
        palette=[COLORS.get(idx, "#7f7f7f") for idx in counts.index]
    )
    
    plt.title("ADNP Variant Distribution by Clinical Significance")
    plt.xlabel("Number of Variants")
    plt.ylabel("Classification")
    
    plt.tight_layout()
    plt.savefig(out_path / f"label_distribution.{cfg.output.figure_format}", dpi=cfg.output.figure_dpi)
    plt.close()
    
    logger.info("Saved label distribution plot.")


def plot_mutation_hotspots(df: pd.DataFrame, protein_length: int, output_dir: str) -> None:
    """
    Plot the distribution of mutations along the protein sequence.
    Overlay known domains to show functional hotspots.
    """
    cfg = get_config()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    from src.common.constants import ADNP_ZINC_FINGERS, ADNP_HOMEOBOX, NAP_START_POSITION

    plt.figure(figsize=(15, 6))
    
    # Filter valid positions
    df_pos = df[df["position"] > 0]
    
    # KDE plot of mutation density
    if df_pos["label"].nunique() > 1:
        sns.kdeplot(
            data=df_pos, 
            x="position", 
            hue="label",
            palette={1: COLORS[1], 0: COLORS[0]},
            fill=True,
            alpha=0.5,
            common_norm=False,
            warn_singular=False
        )
    else:
        sns.kdeplot(
            data=df_pos, 
            x="position", 
            color=COLORS[1],
            fill=True,
            alpha=0.5,
            warn_singular=False
        )
    
    # Draw domains as colored blocks at the bottom
    ax = plt.gca()
    y_min, y_max = ax.get_ylim()
    block_y = y_min - (y_max - y_min) * 0.05
    block_h = (y_max - y_min) * 0.03
    
    # Zinc fingers (Orange)
    for start, end in ADNP_ZINC_FINGERS:
        ax.add_patch(plt.Rectangle((start, block_y), end - start, block_h, color="#ff7f0e", alpha=0.7))
    
    # Homeobox (Purple)
    ax.add_patch(plt.Rectangle((ADNP_HOMEOBOX[0], block_y), ADNP_HOMEOBOX[1] - ADNP_HOMEOBOX[0], block_h, color="#9467bd", alpha=0.7))
    
    # NAP (Green)
    ax.add_patch(plt.Rectangle((NAP_START_POSITION, block_y), 8, block_h, color="#2ca02c", alpha=0.9))
    
    # Custom legend for domains
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#ff7f0e", alpha=0.7, label="Zinc Finger"),
        Patch(facecolor="#9467bd", alpha=0.7, label="Homeobox"),
        Patch(facecolor="#2ca02c", alpha=0.9, label="NAP Peptide"),
    ]
    ax.legend(handles=legend_elements, loc="upper right")
    
    plt.xlim(0, protein_length)
    plt.title("ADNP Mutation Hotspots & Functional Domains")
    plt.xlabel("Amino Acid Position")
    plt.ylabel("Density of Mutations")
    
    plt.tight_layout()
    plt.savefig(out_path / f"mutation_hotspots.{cfg.output.figure_format}", dpi=cfg.output.figure_dpi)
    plt.close()
    
    logger.info("Saved mutation hotspots plot.")


def plot_physicochemical_shifts(df: pd.DataFrame, features_df: pd.DataFrame, output_dir: str) -> None:
    """
    Plot shifts in physicochemical properties (Pathogenic vs Benign).
    Shows the biological reality of why these mutations are pathogenic.
    """
    cfg = get_config()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # Merge label with features
    df_merged = pd.concat([df[["label"]], features_df], axis=1)
    
    # Select key physicochemical features
    props = ["PHYS_MW", "PHYS_pI", "PHYS_GRAVY", "PHYS_net_charge"]
    valid_props = [p for p in props if p in df_merged.columns]
    
    if not valid_props:
        return
        
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    titles = {
        "PHYS_MW": "Molecular Weight (Daltons)",
        "PHYS_pI": "Isoelectric Point (pI)",
        "PHYS_GRAVY": "Hydropathy (GRAVY)",
        "PHYS_net_charge": "Net Charge (pH 7.4)",
    }
    
    for i, prop in enumerate(valid_props):
        sns.violinplot(
            data=df_merged,
            x="label",
            y=prop,
            palette={1: COLORS[1], 0: COLORS[0], "1": COLORS["1"], "0": COLORS["0"]},
            inner="quartile",
            ax=axes[i]
        )
        axes[i].set_title(titles.get(prop, prop))
        axes[i].set_xlabel("0 = Benign, 1 = Pathogenic")
        axes[i].set_ylabel("")
        
    plt.tight_layout()
    plt.savefig(out_path / f"physicochemical_shifts.{cfg.output.figure_format}", dpi=cfg.output.figure_dpi)
    plt.close()
    
    logger.info("Saved physicochemical shifts plot.")


def plot_embedding_projection(
    embeddings: np.ndarray, 
    labels: np.ndarray, 
    output_dir: str,
    method: str = "pca"
) -> None:
    """
    Project high-dimensional ESM-2 embeddings to 2D for visualization.
    Shows if the language model naturally separates pathogenic/benign.
    """
    cfg = get_config()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    if len(embeddings) < 5:
        logger.warning("Too few samples for projection.")
        return
        
    if method == "pca":
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2, random_state=cfg.project.seed)
        title = "PCA of ESM-2 Embeddings"
    elif method == "tsne":
        from sklearn.manifold import TSNE
        perplexity = min(30, len(embeddings) - 1)
        reducer = TSNE(n_components=2, perplexity=perplexity, random_state=cfg.project.seed)
        title = "t-SNE of ESM-2 Embeddings"
    else:
        raise ValueError(f"Unknown projection method: {method}")
        
    proj = reducer.fit_transform(embeddings)
    
    plt.figure(figsize=(10, 8))
    
    # Plot benign (0)
    mask_0 = labels == 0
    plt.scatter(proj[mask_0, 0], proj[mask_0, 1], c=COLORS[0], label="Benign", alpha=0.7, s=50, edgecolor="k")
    
    # Plot pathogenic (1)
    mask_1 = labels == 1
    plt.scatter(proj[mask_1, 0], proj[mask_1, 1], c=COLORS[1], label="Pathogenic", alpha=0.7, s=50, edgecolor="k")
    
    plt.title(title)
    plt.xlabel(f"{method.upper()} 1")
    plt.ylabel(f"{method.upper()} 2")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(out_path / f"embedding_{method}.{cfg.output.figure_format}", dpi=cfg.output.figure_dpi)
    plt.close()
    
    logger.info("Saved embedding projection plot (%s).", method)


def generate_full_eda(
    df: pd.DataFrame, 
    classical_features: pd.DataFrame, 
    embeddings: Optional[np.ndarray],
    output_dir: str
) -> None:
    """Run all EDA visualizations."""
    cfg = get_config()
    
    logger.info("Generating EDA visualizations in %s...", output_dir)
    
    plot_label_distribution(df, output_dir)
    
    if "position" in df.columns:
        plot_mutation_hotspots(df, cfg.reference.protein_length, output_dir)
        
    plot_physicochemical_shifts(df, classical_features, output_dir)
    
    if embeddings is not None:
        plot_embedding_projection(embeddings, df["label"].values, output_dir, method="pca")
        if len(embeddings) > 10:
            plot_embedding_projection(embeddings, df["label"].values, output_dir, method="tsne")
