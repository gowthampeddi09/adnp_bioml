"""
ADNP BioML — Feature Pipeline Orchestrator
=============================================
Combines classical biological features + protein language model embeddings
into a unified feature matrix for ML training.

THE FEATURE ENGINEERING PHILOSOPHY:
We combine TWO fundamentally different approaches:

1. CLASSICAL FEATURES (hand-engineered, biology-driven):
   - AAC: 20 features (amino acid frequencies)
   - DPC: 400 features (dipeptide frequencies)
   - Physicochemical: ~15 features (MW, pI, GRAVY, charge, etc.)
   - K-mers: Top N k-mer frequencies
   - Sequence properties: Length, disorder fraction, etc.

   WHY: These are INTERPRETABLE. When SHAP says "feature DPC_CY is important,"
   we know it means "the frequency of Cysteine-Tyrosine dipeptides matters" —
   directly translatable to biological insight.

2. TRANSFORMER EMBEDDINGS (learned, evolution-driven):
   - ESM-2 or ProtBERT embeddings (320-1280 dimensions)

   WHY: These capture evolutionary and structural patterns that classical
   features miss. ESM-2 was trained on 250 million protein sequences and
   learned the "grammar" of proteins — patterns invisible to hand-crafted
   features.

COMBINING THEM:
We concatenate both feature sets and let the model decide which to use.
This is the INDUSTRY STANDARD in bioinformatics ML (papers in Nature Methods,
Bioinformatics journal, etc. all do this).
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.biology.protein import ProteinSequence
from src.common.constants import AMINO_ACIDS
from src.common.config import get_config
from src.common.logging import get_logger

logger = get_logger(__name__)


# =============================================================================
# CLASSICAL FEATURE EXTRACTION
# =============================================================================

def extract_aac(sequence: str) -> np.ndarray:
    """
    Amino Acid Composition (AAC) — 20 features.

    Calculates the fraction of each of the 20 standard amino acids.
    This is the simplest protein descriptor but surprisingly effective.

    Args:
        sequence: Protein sequence string.

    Returns:
        numpy array of shape (20,).
    """
    total = len(sequence)
    if total == 0:
        return np.zeros(20)
    counts = Counter(sequence.upper())
    return np.array([counts.get(aa, 0) / total for aa in AMINO_ACIDS])


def extract_dpc(sequence: str) -> np.ndarray:
    """
    Dipeptide Composition (DPC) — 400 features.

    Calculates the fraction of each of 400 possible dipeptides (AA pairs).
    Captures local sequence ordering that AAC misses.

    Args:
        sequence: Protein sequence string.

    Returns:
        numpy array of shape (400,).
    """
    seq = sequence.upper()
    total = len(seq) - 1
    if total <= 0:
        return np.zeros(400)

    counts: Dict[str, int] = {}
    for i in range(len(seq) - 1):
        dp = seq[i:i + 2]
        if all(c in AMINO_ACIDS for c in dp):
            counts[dp] = counts.get(dp, 0) + 1

    features = []
    for a1 in AMINO_ACIDS:
        for a2 in AMINO_ACIDS:
            features.append(counts.get(f"{a1}{a2}", 0) / total)

    return np.array(features)


def extract_physicochemical(sequence: str) -> np.ndarray:
    """
    Physicochemical properties — ~15 features.

    Uses the ProteinSequence class to compute all properties at once.

    Args:
        sequence: Protein sequence string.

    Returns:
        numpy array of physicochemical features.
    """
    protein = ProteinSequence(sequence)
    props = protein.get_all_properties()
    return np.array(list(props.values()))


def extract_kmer_features(
    sequence: str,
    k: int = 3,
    top_n: Optional[int] = None,
    vocabulary: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    K-mer frequency features.

    For k=3, there are 20³ = 8000 possible tripeptides.
    We typically keep only the top N most variable ones.

    Args:
        sequence: Protein sequence string.
        k: K-mer length (default 3).
        top_n: Keep only top N k-mers by frequency (None = keep all).
        vocabulary: Fixed k-mer vocabulary (for consistency across samples).

    Returns:
        Tuple of (feature_array, k-mer_names).
    """
    seq = sequence.upper()
    total = len(seq) - k + 1
    if total <= 0:
        if vocabulary:
            return np.zeros(len(vocabulary)), vocabulary
        return np.zeros(0), []

    counts: Dict[str, int] = {}
    for i in range(total):
        kmer = seq[i:i + k]
        if all(c in AMINO_ACIDS for c in kmer):
            counts[kmer] = counts.get(kmer, 0) + 1

    if vocabulary:
        features = np.array([counts.get(km, 0) / total for km in vocabulary])
        return features, vocabulary
    else:
        # Sort by frequency for reproducibility
        sorted_kmers = sorted(counts.keys())
        if top_n and len(sorted_kmers) > top_n:
            # Keep top N by frequency
            top_kmers = sorted(counts.keys(), key=lambda x: counts[x], reverse=True)[:top_n]
            sorted_kmers = sorted(top_kmers)
        features = np.array([counts.get(km, 0) / total for km in sorted_kmers])
        return features, sorted_kmers


def extract_mutation_features(
    sequence: str,
    wildtype_sequence: str,
    position: int,
    reference_aa: str,
    alternate_aa: str,
) -> np.ndarray:
    """
    Mutation-specific features.

    These features describe the CHANGE caused by the mutation, not just
    the resulting sequence. This is crucial because pathogenicity depends
    on WHAT CHANGED, not just WHAT THE SEQUENCE IS.

    Features computed:
    1. Position relative to protein length (normalized 0-1)
    2. Change in hydrophobicity
    3. Change in charge
    4. Change in volume
    5. Change in polarity
    6. Is the mutation in a zinc finger? (binary)
    7. Is the mutation in the homeobox? (binary)
    8. Is the mutation in the NAP peptide? (binary)
    9. Is it a truncation? (binary)
    10. Sequence length change
    11. Grantham distance (biochemical distance between amino acids)

    Args:
        sequence: Mutant protein sequence.
        wildtype_sequence: Wild-type protein sequence.
        position: Mutation position (1-indexed).
        reference_aa: Reference amino acid.
        alternate_aa: Alternate amino acid.

    Returns:
        numpy array of mutation-specific features.
    """
    from src.common.constants import (
        HYDROPHOBICITY, CHARGE, VOLUME, POLARITY,
        ADNP_ZINC_FINGERS, ADNP_HOMEOBOX, NAP_START_POSITION,
    )

    features = []

    # 1. Normalized position
    wt_len = len(wildtype_sequence) if wildtype_sequence else 1
    features.append(position / wt_len if wt_len > 0 else 0)

    # 2-5. Physicochemical property changes
    ref = reference_aa.upper()
    alt = alternate_aa.upper()

    if alt == "*":
        # Truncation — max disruption scores
        features.extend([5.0, 2.0, 200.0, 15.0])
    else:
        features.append(HYDROPHOBICITY.get(alt, 0) - HYDROPHOBICITY.get(ref, 0))
        features.append(CHARGE.get(alt, 0) - CHARGE.get(ref, 0))
        features.append(VOLUME.get(alt, 0) - VOLUME.get(ref, 0))
        features.append(POLARITY.get(alt, 0) - POLARITY.get(ref, 0))

    # 6. Is in zinc finger?
    in_zf = any(start <= position <= end for start, end in ADNP_ZINC_FINGERS)
    features.append(float(in_zf))

    # 7. Is in homeobox?
    in_hbox = ADNP_HOMEOBOX[0] <= position <= ADNP_HOMEOBOX[1]
    features.append(float(in_hbox))

    # 8. Is in NAP peptide region?
    in_nap = NAP_START_POSITION <= position <= NAP_START_POSITION + 8
    features.append(float(in_nap))

    # 9. Is truncation?
    features.append(float(alt == "*"))

    # 10. Sequence length change
    features.append(len(sequence) - len(wildtype_sequence))

    # 11. Grantham distance (simplified)
    if alt != "*":
        hydro_diff = abs(HYDROPHOBICITY.get(alt, 0) - HYDROPHOBICITY.get(ref, 0))
        vol_diff = abs(VOLUME.get(alt, 0) - VOLUME.get(ref, 0))
        pol_diff = abs(POLARITY.get(alt, 0) - POLARITY.get(ref, 0))
        grantham = (hydro_diff * 2 + vol_diff * 0.5 + pol_diff * 1.5)
        features.append(grantham)
    else:
        features.append(200.0)  # Maximum disruption

    return np.array(features)


# =============================================================================
# FEATURE PIPELINE
# =============================================================================

def get_classical_feature_names() -> List[str]:
    """Get the names of all classical features for interpretability."""
    names = []

    # AAC (20)
    names.extend([f"AAC_{aa}" for aa in AMINO_ACIDS])

    # DPC (400)
    names.extend([f"DPC_{a1}{a2}" for a1 in AMINO_ACIDS for a2 in AMINO_ACIDS])

    # Physicochemical (~15)
    phys_names = [
        "MW", "length", "pI", "net_charge", "GRAVY", "instability",
        "helix_prop", "sheet_prop", "frac_charged", "frac_hydrophobic",
        "frac_polar", "frac_aromatic", "frac_tiny", "frac_proline", "frac_glycine",
    ]
    names.extend([f"PHYS_{n}" for n in phys_names])

    # Mutation features (11)
    mut_names = [
        "norm_position", "delta_hydrophobicity", "delta_charge",
        "delta_volume", "delta_polarity", "in_zinc_finger", "in_homeobox",
        "in_nap_peptide", "is_truncation", "length_change", "grantham_distance",
    ]
    names.extend([f"MUT_{n}" for n in mut_names])

    return names


def extract_all_classical_features(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, List[str]]:
    """
    Extract all classical features for an entire dataset.

    Args:
        df: DataFrame with columns: sequence, wildtype_sequence (optional),
            position, reference_aa, alternate_aa.

    Returns:
        Tuple of (feature_matrix, feature_names).
    """
    logger.info("Extracting classical features for %d sequences...", len(df))

    all_features = []

    for idx, row in df.iterrows():
        seq = row["sequence"]

        # AAC
        aac = extract_aac(seq)

        # DPC
        dpc = extract_dpc(seq)

        # Physicochemical
        try:
            phys = extract_physicochemical(seq)
        except Exception:
            phys = np.zeros(15)

        # Mutation features
        if "position" in row and row.get("mutation_type") != "wildtype":
            wt_seq = row.get("wildtype_sequence", seq) if "wildtype_sequence" in df.columns else seq
            mut_feats = extract_mutation_features(
                seq,
                wt_seq if isinstance(wt_seq, str) else seq,
                int(row.get("position", 0)),
                str(row.get("reference_aa", "-")),
                str(row.get("alternate_aa", "-")),
            )
        else:
            mut_feats = np.zeros(11)

        # Concatenate all features
        combined = np.concatenate([aac, dpc, phys, mut_feats])
        all_features.append(combined)

    feature_matrix = np.array(all_features)
    feature_names = get_classical_feature_names()

    # Ensure dimensions match
    if feature_matrix.shape[1] != len(feature_names):
        logger.warning(
            "Feature dimension mismatch: matrix has %d columns, names has %d entries",
            feature_matrix.shape[1], len(feature_names),
        )
        # Adjust names
        feature_names = [f"feature_{i}" for i in range(feature_matrix.shape[1])]

    logger.info(
        "Classical features extracted: %d samples × %d features",
        feature_matrix.shape[0], feature_matrix.shape[1],
    )
    return feature_matrix, feature_names
