"""
ADNP BioML — Variant Analysis
================================
Variant calling, annotation, and impact prediction.

This module handles the GENOMIC side of ADNP analysis:
1. SNP detection (comparing sequences to reference)
2. Variant annotation (ClinVar significance, conservation scores)
3. Impact prediction (using protein-level features)
4. Variant classification (pathogenic vs benign)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.biology.alignment import needleman_wunsch, BLOSUM62, get_substitution_score
from src.biology.protein import ProteinSequence
from src.biology.domains import detect_all_domains, check_mutation_in_domain
from src.biology.motifs import scan_motifs, check_mutation_disrupts_motif
from src.common.constants import (
    GRANTHAM_CONSERVATIVE_THRESHOLD,
    GRANTHAM_MODERATELY_CONSERVATIVE_THRESHOLD,
    GRANTHAM_MODERATELY_RADICAL_THRESHOLD,
    HYDROPHOBICITY, VOLUME, POLARITY,
)
from src.common.logging import get_logger
from src.common.types import Variant, MutationType

logger = get_logger(__name__)


def detect_variants(
    reference_seq: str,
    query_seq: str,
    reference_name: str = "reference",
    query_name: str = "query",
) -> List[Variant]:
    """
    Detect protein-level variants by aligning query against reference.

    This is protein-level "variant calling" — comparing a protein
    sequence against the reference to find substitutions.

    Args:
        reference_seq: Reference protein sequence (e.g., ADNP wildtype).
        query_seq: Query protein sequence (e.g., patient sample).
        reference_name: Name of the reference.
        query_name: Name of the query.

    Returns:
        List of detected Variant objects.
    """
    # Align sequences
    alignment = needleman_wunsch(reference_seq, query_seq)

    variants = []
    ref_pos = 0  # Position in the reference sequence

    for i in range(alignment.alignment_length):
        ref_char = alignment.aligned_seq1[i]
        qry_char = alignment.aligned_seq2[i]

        if ref_char != "-":
            ref_pos += 1

        if ref_char == "-" or qry_char == "-":
            # Insertion or deletion
            if ref_char == "-":
                variants.append(Variant(
                    position=ref_pos,
                    reference="-",
                    alternate=qry_char,
                    mutation_type=MutationType.INSERTION,
                    hgvs_protein=f"p.ins{qry_char}",
                    source=query_name,
                ))
            else:
                variants.append(Variant(
                    position=ref_pos,
                    reference=ref_char,
                    alternate="-",
                    mutation_type=MutationType.DELETION,
                    hgvs_protein=f"p.{ref_char}{ref_pos}del",
                    source=query_name,
                ))

        elif ref_char != qry_char:
            # Substitution
            if qry_char == "*":
                mut_type = MutationType.NONSENSE
            else:
                mut_type = MutationType.MISSENSE

            variants.append(Variant(
                position=ref_pos,
                reference=ref_char,
                alternate=qry_char,
                mutation_type=mut_type,
                hgvs_protein=f"p.{ref_char}{ref_pos}{qry_char}",
                source=query_name,
            ))

    logger.info(
        "Detected %d variants in %s vs %s",
        len(variants), query_name, reference_name,
    )
    return variants


def compute_grantham_score(aa1: str, aa2: str) -> float:
    """
    Compute the Grantham distance between two amino acids.

    Grantham (1974) proposed this metric based on:
    - Composition (atomic composition)
    - Polarity
    - Molecular volume

    The score ranges from 0 (identical) to ~215 (most different).

    Classification:
    - 0-60: Conservative substitution (usually benign)
    - 61-100: Moderately conservative
    - 101-150: Moderately radical
    - >150: Radical substitution (usually pathogenic)

    Args:
        aa1: First amino acid (single letter).
        aa2: Second amino acid (single letter).

    Returns:
        Grantham distance score.
    """
    if aa1 == aa2:
        return 0.0

    if aa1 == "*" or aa2 == "*":
        return 215.0  # Maximum disruption for stop codons

    # Simplified Grantham using our constants
    hydro_diff = abs(HYDROPHOBICITY.get(aa1, 0) - HYDROPHOBICITY.get(aa2, 0))
    vol_diff = abs(VOLUME.get(aa1, 0) - VOLUME.get(aa2, 0))
    pol_diff = abs(POLARITY.get(aa1, 0) - POLARITY.get(aa2, 0))

    # Grantham formula (simplified)
    score = 50.723 + 1.833 * hydro_diff + 0.1018 * vol_diff + 4.876 * pol_diff
    return min(score, 215.0)


def classify_substitution(grantham_score: float) -> str:
    """Classify a substitution based on Grantham score."""
    if grantham_score <= GRANTHAM_CONSERVATIVE_THRESHOLD:
        return "conservative"
    elif grantham_score <= GRANTHAM_MODERATELY_CONSERVATIVE_THRESHOLD:
        return "moderately_conservative"
    elif grantham_score <= GRANTHAM_MODERATELY_RADICAL_THRESHOLD:
        return "moderately_radical"
    else:
        return "radical"


def annotate_variants(
    variants: List[Variant],
    reference_seq: str,
    gene_name: str = "ADNP",
) -> List[Dict]:
    """
    Annotate variants with comprehensive biological information.

    For each variant, compute:
    1. Grantham score (biochemical distance)
    2. BLOSUM62 score (evolutionary probability)
    3. Domain location (zinc finger, homeobox, NAP)
    4. Motif disruption
    5. Protein property changes
    6. Pathogenicity prediction features

    Args:
        variants: List of Variant objects.
        reference_seq: Reference protein sequence.
        gene_name: Gene name for domain detection.

    Returns:
        List of annotation dictionaries.
    """
    # Pre-compute domains and motifs for the reference
    domains = detect_all_domains(reference_seq, gene_name)
    motif_hits = scan_motifs(reference_seq)

    annotations = []

    for variant in variants:
        annotation: Dict = {
            "variant": str(variant),
            "position": variant.position,
            "reference": variant.reference,
            "alternate": variant.alternate,
            "mutation_type": variant.mutation_type.value,
        }

        # 1. Grantham score
        if variant.mutation_type == MutationType.MISSENSE:
            grantham = compute_grantham_score(variant.reference, variant.alternate)
            annotation["grantham_score"] = grantham
            annotation["substitution_class"] = classify_substitution(grantham)
        elif variant.mutation_type == MutationType.NONSENSE:
            annotation["grantham_score"] = 215.0
            annotation["substitution_class"] = "radical"
        else:
            annotation["grantham_score"] = 0.0
            annotation["substitution_class"] = "unknown"

        # 2. BLOSUM62 score
        if variant.reference and variant.alternate and variant.alternate != "*":
            annotation["blosum62_score"] = get_substitution_score(
                variant.reference, variant.alternate,
            )
        else:
            annotation["blosum62_score"] = -4  # Worst score

        # 3. Domain location
        domain = check_mutation_in_domain(variant.position, domains)
        if domain:
            annotation["domain"] = domain.name
            annotation["domain_type"] = domain.domain_type
            annotation["in_functional_domain"] = True
        else:
            annotation["domain"] = None
            annotation["domain_type"] = None
            annotation["in_functional_domain"] = False

        # 4. Motif disruption
        disrupted = check_mutation_disrupts_motif(variant.position, motif_hits)
        annotation["disrupted_motifs"] = [m.name for m in disrupted]
        annotation["n_disrupted_motifs"] = len(disrupted)

        # 5. Property changes
        if variant.reference in HYDROPHOBICITY and variant.alternate in HYDROPHOBICITY:
            annotation["delta_hydrophobicity"] = (
                HYDROPHOBICITY[variant.alternate] - HYDROPHOBICITY[variant.reference]
            )
        else:
            annotation["delta_hydrophobicity"] = 0.0

        # 6. Conservation-based prediction
        # Simple heuristic: variants in domains with high Grantham scores are likely pathogenic
        pathogenicity_score = 0.0
        if annotation.get("in_functional_domain"):
            pathogenicity_score += 0.3
        if annotation.get("grantham_score", 0) > 100:
            pathogenicity_score += 0.3
        if annotation.get("n_disrupted_motifs", 0) > 0:
            pathogenicity_score += 0.2
        if variant.mutation_type == MutationType.NONSENSE:
            pathogenicity_score += 0.5
        annotation["pathogenicity_score"] = min(pathogenicity_score, 1.0)

        annotations.append(annotation)

    logger.info("Annotated %d variants", len(annotations))
    return annotations


def generate_variant_report(
    annotations: List[Dict],
    gene_name: str = "ADNP",
) -> str:
    """
    Generate a human-readable variant analysis report.

    Args:
        annotations: List of variant annotation dicts.
        gene_name: Gene name.

    Returns:
        Formatted report string.
    """
    lines = [
        f"{'═' * 70}",
        f"  VARIANT ANALYSIS REPORT — {gene_name}",
        f"{'═' * 70}",
        f"  Total variants analyzed: {len(annotations)}",
        "",
    ]

    # Summary statistics
    by_type = defaultdict(int)
    by_class = defaultdict(int)
    in_domain = 0
    for ann in annotations:
        by_type[ann.get("mutation_type", "unknown")] += 1
        by_class[ann.get("substitution_class", "unknown")] += 1
        if ann.get("in_functional_domain"):
            in_domain += 1

    lines.append("  Mutation types:")
    for mt, count in sorted(by_type.items()):
        lines.append(f"    {mt}: {count}")

    lines.append(f"\n  Variants in functional domains: {in_domain}/{len(annotations)}")

    lines.append("\n  Substitution classes:")
    for sc, count in sorted(by_class.items()):
        lines.append(f"    {sc}: {count}")

    # Top pathogenic variants
    sorted_ann = sorted(annotations, key=lambda x: x.get("pathogenicity_score", 0), reverse=True)

    lines.append(f"\n{'─' * 70}")
    lines.append("  TOP PREDICTED PATHOGENIC VARIANTS:")
    lines.append(f"{'─' * 70}")

    for ann in sorted_ann[:10]:
        lines.append(
            f"  {ann['reference']}{ann['position']}{ann['alternate']} | "
            f"Grantham={ann.get('grantham_score', 0):.0f} ({ann.get('substitution_class', '?')}) | "
            f"Domain: {ann.get('domain', 'none')} | "
            f"PathScore: {ann.get('pathogenicity_score', 0):.2f}"
        )

    return "\n".join(lines)
