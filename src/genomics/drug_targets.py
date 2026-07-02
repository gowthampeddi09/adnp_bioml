"""
ADNP BioML — Drug Target Identification
==========================================
Identify potential drug targets and therapeutic strategies based on
ADNP mutation analysis.

BIOLOGICAL CONTEXT:
ADNP is a challenging drug target because it's a transcription factor
(notoriously "undruggable"). Current therapeutic approaches:

1. NAP PEPTIDE (davunetide/CP201):
   - The 8-amino-acid neuroprotective peptide derived from ADNP
   - Mechanism: Promotes microtubule stability, protects neurons
   - Clinical trials for PSP (progressive supranuclear palsy)
   - Could potentially compensate for ADNP haploinsufficiency

2. CHROMATIN REMODELING:
   - ADNP is part of the ChAHP complex (with CHD4 and HP1)
   - Targeting chromatin remodelers could compensate for ADNP loss

3. DOWNSTREAM PATHWAY CORRECTION:
   - ADNP regulates autophagy (via WDR5-ADNP interaction)
   - ADNP regulates Wnt signaling pathway
   - Targeting these pathways could bypass ADNP dysfunction

This module identifies which of these strategies is most relevant
for a given ADNP mutation.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.biology.domains import detect_all_domains, check_mutation_in_domain
from src.biology.motifs import scan_motifs, check_mutation_disrupts_motif
from src.common.constants import (
    NAP_PEPTIDE, NAP_START_POSITION,
    ADNP_ZINC_FINGERS, ADNP_HOMEOBOX,
)
from src.common.logging import get_logger
from src.common.types import Variant, MutationType

logger = get_logger(__name__)


# =============================================================================
# ADNP INTERACTION NETWORK
# =============================================================================
# ADNP's known protein-protein interactions (from BioGRID, STRING)

ADNP_INTERACTIONS = {
    "CHD4": {
        "function": "Chromatin remodeling (NuRD complex)",
        "interaction_type": "Physical",
        "relevance": "ADNP + CHD4 + HP1 form the ChAHP complex for gene silencing",
        "druggability": "Indirect — HDAC inhibitors affect NuRD function",
    },
    "HP1": {
        "function": "Heterochromatin maintenance",
        "interaction_type": "Physical (via PxVxL motif)",
        "relevance": "ADNP recruits HP1 to silence developmental genes",
        "druggability": "PxVxL peptide mimetics could rescue interaction",
    },
    "WDR5": {
        "function": "Histone methylation (MLL/SET1 complex)",
        "interaction_type": "Physical",
        "relevance": "ADNP-WDR5 interaction regulates H3K4 methylation",
        "druggability": "WDR5 inhibitors are in development for cancer",
    },
    "BECN1": {
        "function": "Autophagy initiation",
        "interaction_type": "Functional",
        "relevance": "ADNP regulates autophagy via Beclin-1",
        "druggability": "Autophagy modulators (rapamycin analogs)",
    },
    "GSK3B": {
        "function": "Wnt signaling, tau phosphorylation",
        "interaction_type": "Functional",
        "relevance": "ADNP regulates GSK3β → Wnt pathway → neurodevelopment",
        "druggability": "GSK3β inhibitors (lithium, tideglusib)",
    },
    "CTNNB1": {
        "function": "Wnt signaling (β-catenin)",
        "interaction_type": "Functional",
        "relevance": "ADNP transcription affects Wnt/β-catenin signaling",
        "druggability": "Multiple Wnt pathway modulators in trials",
    },
}

# Pathway associations
ADNP_PATHWAYS = {
    "Chromatin remodeling": {
        "genes": ["CHD4", "HP1", "HDAC1", "HDAC2"],
        "description": "ADNP participates in chromatin remodeling via the ChAHP complex",
        "drug_strategies": [
            "HDAC inhibitors (vorinostat, romidepsin) to compensate for chromatin dysregulation",
            "BET inhibitors to modulate chromatin reading",
        ],
    },
    "Wnt signaling": {
        "genes": ["GSK3B", "CTNNB1", "APC", "DVL1"],
        "description": "ADNP loss dysregulates Wnt signaling → aberrant neurodevelopment",
        "drug_strategies": [
            "GSK3β inhibitors (lithium, tideglusib) to stabilize β-catenin",
            "Wnt agonists for severe loss-of-function mutations",
        ],
    },
    "Autophagy": {
        "genes": ["BECN1", "ATG5", "ATG7", "MTOR"],
        "description": "ADNP regulates autophagy; dysfunction → protein aggregate accumulation",
        "drug_strategies": [
            "mTOR inhibitors (rapamycin) to enhance autophagy",
            "Trehalose as autophagy enhancer (natural compound)",
        ],
    },
    "Neuroprotection (NAP)": {
        "genes": ["ADNP", "TUBA1A", "MAP2", "MAPT"],
        "description": "NAP peptide from ADNP stabilizes microtubules → neuroprotection",
        "drug_strategies": [
            "Intranasal NAP peptide (davunetide/CP201) administration",
            "Microtubule stabilizers (epothilone D, NAP analogs)",
        ],
    },
}


def identify_affected_pathways(
    variants: List[Variant],
    reference_seq: str,
) -> List[Dict]:
    """
    Identify which biological pathways are affected by the mutations.

    Args:
        variants: List of ADNP variants.
        reference_seq: ADNP reference sequence.

    Returns:
        List of affected pathway dicts with therapeutic strategies.
    """
    domains = detect_all_domains(reference_seq, "ADNP")
    motif_hits = scan_motifs(reference_seq)

    affected = []

    for variant in variants:
        domain = check_mutation_in_domain(variant.position, domains)
        disrupted_motifs = check_mutation_disrupts_motif(variant.position, motif_hits)

        # Determine affected pathways
        pathways_hit = set()

        if domain:
            if "zinc_finger" in domain.domain_type:
                pathways_hit.add("Chromatin remodeling")
                pathways_hit.add("Wnt signaling")
            elif "homeobox" in domain.domain_type:
                pathways_hit.add("Chromatin remodeling")
            elif "nap" in domain.domain_type.lower():
                pathways_hit.add("Neuroprotection (NAP)")

        # HP1 binding motif disruption
        for motif in disrupted_motifs:
            if "hp1" in motif.name.lower() or "pxvxl" in motif.name.lower():
                pathways_hit.add("Chromatin remodeling")
            if "nap" in motif.name.lower():
                pathways_hit.add("Neuroprotection (NAP)")

        # Truncation mutations affect everything downstream
        if variant.mutation_type == MutationType.NONSENSE:
            # Check which domains are lost
            for d in domains:
                if d.start >= variant.position:
                    if "zinc_finger" in d.domain_type:
                        pathways_hit.add("Chromatin remodeling")
                    elif "nap" in d.domain_type.lower():
                        pathways_hit.add("Neuroprotection (NAP)")

            # If truncated before position ~700, most function is lost
            if variant.position < 700:
                pathways_hit.update(ADNP_PATHWAYS.keys())

        affected.append({
            "variant": f"{variant.reference}{variant.position}{variant.alternate}",
            "domain_affected": domain.name if domain else None,
            "motifs_disrupted": [m.name for m in disrupted_motifs],
            "pathways_affected": list(pathways_hit),
            "n_pathways": len(pathways_hit),
        })

    return affected


def suggest_therapeutic_strategies(
    affected_pathways: List[Dict],
) -> Dict[str, List[str]]:
    """
    Suggest therapeutic strategies based on affected pathways.

    This maps mutation-pathway analysis to actionable drug strategies.

    Args:
        affected_pathways: Output from identify_affected_pathways().

    Returns:
        Dictionary mapping strategy category to specific suggestions.
    """
    # Aggregate all affected pathways
    all_pathways = set()
    for entry in affected_pathways:
        all_pathways.update(entry.get("pathways_affected", []))

    strategies: Dict[str, List[str]] = {}

    for pathway_name in all_pathways:
        if pathway_name in ADNP_PATHWAYS:
            pathway_info = ADNP_PATHWAYS[pathway_name]
            strategies[pathway_name] = pathway_info["drug_strategies"]

    # Always suggest NAP peptide for ADNP mutations (general neuroprotection)
    if "Neuroprotection (NAP)" not in strategies:
        strategies["General neuroprotection"] = [
            "NAP peptide (davunetide/CP201) — compensates for ADNP loss",
            "Consider intranasal delivery for CNS penetration",
        ]

    return strategies


def generate_drug_target_report(
    variants: List[Variant],
    reference_seq: str,
) -> str:
    """
    Generate a comprehensive drug target identification report.

    Args:
        variants: List of ADNP variants.
        reference_seq: Reference ADNP sequence.

    Returns:
        Formatted report string.
    """
    affected = identify_affected_pathways(variants, reference_seq)
    strategies = suggest_therapeutic_strategies(affected)

    lines = [
        "═" * 70,
        "  DRUG TARGET IDENTIFICATION REPORT — ADNP",
        "═" * 70,
        f"  Variants analyzed: {len(variants)}",
        "",
    ]

    # Per-variant analysis
    lines.append("  VARIANT → PATHWAY MAPPING:")
    lines.append("─" * 70)
    for entry in affected:
        pathways = ", ".join(entry["pathways_affected"]) or "No specific pathway"
        lines.append(
            f"  {entry['variant']:>15s} | "
            f"Domain: {entry.get('domain_affected', 'none'):>20s} | "
            f"Pathways: {pathways}"
        )

    # Therapeutic strategies
    lines.append(f"\n{'─' * 70}")
    lines.append("  SUGGESTED THERAPEUTIC STRATEGIES:")
    lines.append("─" * 70)
    for pathway, drugs in strategies.items():
        lines.append(f"\n  {pathway}:")
        for drug in drugs:
            lines.append(f"    → {drug}")

    # Interaction network
    lines.append(f"\n{'─' * 70}")
    lines.append("  ADNP PROTEIN INTERACTION NETWORK:")
    lines.append("─" * 70)
    for partner, info in ADNP_INTERACTIONS.items():
        lines.append(
            f"  {partner:>8s} | {info['function'][:50]:50s} | "
            f"Drug: {info['druggability'][:40]}"
        )

    return "\n".join(lines)
