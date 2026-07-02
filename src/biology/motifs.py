"""
ADNP BioML — Protein Motif Scanning
=====================================
Detect functional motifs and post-translational modification sites.

BIOLOGY LESSON — MOTIFS vs DOMAINS:
- DOMAIN: Large functional unit (50-300+ amino acids), folds independently
- MOTIF: Short sequence pattern (3-20 amino acids), defines a specific function

Motifs include:
1. ENZYME RECOGNITION SITES: Where kinases, glycosylases, etc. modify the protein
2. BINDING SITES: Short sequences that mediate protein-protein interactions
3. SIGNAL PEPTIDES: Direct protein trafficking (NLS, signal peptide, etc.)
4. PROSITE PATTERNS: Curated motif database patterns

POST-TRANSLATIONAL MODIFICATIONS (PTMs):
After a protein is translated, it can be chemically modified:
- PHOSPHORYLATION: Ser/Thr/Tyr + PO4 group (by kinases) → signaling
- GLYCOSYLATION: Asn/Ser/Thr + sugar chain → stability, cell surface
- ACETYLATION: Lys + acetyl group → chromatin regulation
- UBIQUITINATION: Lys + ubiquitin → protein degradation signal
- SUMOYLATION: Lys + SUMO → nuclear function regulation

WHY PTMs MATTER FOR ADNP:
ADNP is heavily regulated by phosphorylation. Mutations at or near
phosphorylation sites can alter ADNP activity even if the protein
folds correctly. This is a subtle but important pathogenic mechanism.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class MotifHit:
    """A detected motif in a protein sequence."""
    name: str
    pattern: str
    start: int          # 1-indexed
    end: int            # 1-indexed, inclusive
    matched_sequence: str
    category: str       # "ptm", "binding", "signal", "functional"
    description: str
    confidence: str     # "high", "medium", "low"


# =============================================================================
# PROSITE-STYLE MOTIF PATTERNS
# =============================================================================
# These patterns follow the PROSITE convention:
#   x = any amino acid
#   [ABC] = one of A, B, or C
#   {ABC} = any except A, B, C
#   (n) or (n,m) = repeat count

MOTIF_PATTERNS: Dict[str, Dict] = {
    # ===== Phosphorylation Sites =====
    # Protein kinases add phosphate groups to Ser, Thr, or Tyr
    "PKC_phospho_site": {
        "regex": r"[ST][RK]",
        "category": "ptm",
        "description": "Protein kinase C phosphorylation site (Ser/Thr followed by basic residue)",
        "confidence": "medium",
    },
    "CK2_phospho_site": {
        "regex": r"[ST][A-Z]{2}[DE]",
        "category": "ptm",
        "description": "Casein kinase II phosphorylation site (S/T-x-x-D/E)",
        "confidence": "medium",
    },
    "tyrosine_kinase_site": {
        "regex": r"[RK][A-Z]{2,3}[DE][A-Z]{2,3}Y",
        "category": "ptm",
        "description": "Tyrosine kinase phosphorylation site",
        "confidence": "low",
    },

    # ===== Glycosylation Sites =====
    "n_glycosylation": {
        "regex": r"N[^P][ST][^P]",
        "category": "ptm",
        "description": "N-linked glycosylation site (N-x-S/T-x, where x≠P). Asparagine gets a sugar chain attached.",
        "confidence": "high",
    },

    # ===== Myristoylation =====
    "n_myristoylation": {
        "regex": r"G[^EDRKHPFYW][^DEQNRHKPFW][ACGSTLMFVN][^DEKRHPFW]",
        "category": "ptm",
        "description": "N-terminal myristoylation site. Lipid modification for membrane association.",
        "confidence": "medium",
    },

    # ===== Amidation =====
    "amidation_site": {
        "regex": r"[A-Z]G[RK][RK]",
        "category": "ptm",
        "description": "Amidation site (x-G-R/K-R/K). C-terminal amidation of bioactive peptides.",
        "confidence": "medium",
    },

    # ===== Functional Motifs =====
    "rgd_cell_attachment": {
        "regex": r"RGD",
        "category": "binding",
        "description": "RGD cell attachment motif. Mediates integrin binding.",
        "confidence": "high",
    },
    "sumo_site": {
        "regex": r"[VILMAFP]K[A-Z]E",
        "category": "ptm",
        "description": "SUMOylation site (ψ-K-x-E, where ψ is hydrophobic). SUMO modification regulates nuclear proteins like ADNP.",
        "confidence": "medium",
    },
    "nuclear_export_signal": {
        "regex": r"L[A-Z]{2,3}L[A-Z]{2,3}L[A-Z]L",
        "category": "signal",
        "description": "Leucine-rich nuclear export signal (NES). Mediates nuclear → cytoplasm transport via CRM1/exportin.",
        "confidence": "low",
    },

    # ===== ADNP-Specific Motifs =====
    "nap_peptide": {
        "regex": r"NAPVSIPQ",
        "category": "functional",
        "description": "NAP neuroprotective octapeptide. Derived from ADNP, protects neurons from oxidative stress. In clinical trials as CP201/davunetide.",
        "confidence": "high",
    },
    "hp1_binding_pxvxl": {
        "regex": r"P[A-Z]V[A-Z]L",
        "category": "binding",
        "description": "HP1 (Heterochromatin Protein 1) binding motif (PxVxL). ADNP interacts with HP1 for chromatin remodeling. Critical for gene silencing.",
        "confidence": "high",
    },
}


def scan_motifs(
    sequence: str,
    patterns: Optional[Dict[str, Dict]] = None,
) -> List[MotifHit]:
    """
    Scan a protein sequence for known motifs.

    This is a simplified version of what PROSITE (prosite.expasy.org)
    and InterPro (interpro.ebi.ac.uk) do with curated pattern databases.

    Args:
        sequence: Protein sequence string.
        patterns: Custom motif patterns. If None, uses default MOTIF_PATTERNS.

    Returns:
        List of MotifHit objects for all detected motifs.
    """
    if patterns is None:
        patterns = MOTIF_PATTERNS

    hits: List[MotifHit] = []
    seq = sequence.upper()

    for motif_name, motif_info in patterns.items():
        regex = re.compile(motif_info["regex"])
        for match in regex.finditer(seq):
            hits.append(MotifHit(
                name=motif_name,
                pattern=motif_info["regex"],
                start=match.start() + 1,  # 1-indexed
                end=match.end(),           # Inclusive
                matched_sequence=match.group(),
                category=motif_info["category"],
                description=motif_info["description"],
                confidence=motif_info["confidence"],
            ))

    # Sort by position
    hits.sort(key=lambda h: h.start)

    # Summary
    categories = {}
    for hit in hits:
        categories[hit.category] = categories.get(hit.category, 0) + 1
    logger.info(
        "Motif scan complete: %d total hits (%s)",
        len(hits),
        ", ".join(f"{k}: {v}" for k, v in sorted(categories.items())),
    )

    return hits


def check_mutation_disrupts_motif(
    position: int,
    motif_hits: List[MotifHit],
) -> List[MotifHit]:
    """
    Check if a mutation at a given position disrupts any detected motif.

    A mutation "disrupts" a motif if the mutation position falls within
    the motif boundaries.

    Args:
        position: 1-indexed amino acid position.
        motif_hits: List of detected motifs.

    Returns:
        List of motifs that are disrupted by the mutation.
    """
    disrupted = []
    for hit in motif_hits:
        if hit.start <= position <= hit.end:
            disrupted.append(hit)
    return disrupted


def generate_motif_report(
    sequence: str,
    hits: List[MotifHit],
    gene_name: str = "ADNP",
) -> str:
    """
    Generate a human-readable motif analysis report.

    Args:
        sequence: Protein sequence.
        hits: Detected motif hits.
        gene_name: Gene name for context.

    Returns:
        Formatted report string.
    """
    lines = [
        f"═══ Motif Analysis Report: {gene_name} ═══",
        f"Protein length: {len(sequence)} amino acids",
        f"Total motifs detected: {len(hits)}",
        "",
    ]

    # Group by category
    by_category: Dict[str, List[MotifHit]] = {}
    for hit in hits:
        by_category.setdefault(hit.category, []).append(hit)

    for category, cat_hits in sorted(by_category.items()):
        lines.append(f"── {category.upper()} ({len(cat_hits)} hits) ──")
        for hit in cat_hits:
            lines.append(
                f"  [{hit.confidence:>6}] {hit.name}: "
                f"pos {hit.start}-{hit.end} "
                f"'{hit.matched_sequence}'"
            )
            lines.append(f"           {hit.description}")
        lines.append("")

    return "\n".join(lines)
