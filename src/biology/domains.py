"""
ADNP BioML — Protein Domain Detection
========================================
Detect functional domains within protein sequences, with focus on ADNP.

BIOLOGY LESSON — PROTEIN DOMAINS:
A domain is a structural/functional unit within a protein that can
fold independently and often performs a specific function.

ADNP CONTAINS THESE KEY DOMAINS:
1. ZINC FINGERS (C2H2 type) × 9:
   - Each zinc finger has the pattern: C-X(2-4)-C-X(12)-H-X(3-5)-H
   - "C2H2" means 2 cysteines and 2 histidines coordinate one zinc ion
   - Function: DNA binding (each finger contacts 3 base pairs of DNA)
   - ADNP has 9 zinc fingers → can recognize ~27 bp of DNA
   - Mutations in any Cys or His residue DESTROY the zinc finger

2. HOMEOBOX DOMAIN:
   - ~60 amino acids, forms a helix-turn-helix DNA-binding motif
   - Function: Transcription factor activity; controls gene expression
   - ADNP's homeobox is involved in brain development genes

3. NAP PEPTIDE (NAPVSIPQ):
   - 8-amino-acid neuroprotective peptide
   - Derived from the ADNP protein (residues 354-361)
   - In clinical trials as CP201/davunetide
   - Protects neurons from oxidative stress and toxins
   - Mutations disrupting this motif → loss of neuroprotection

4. NUCLEAR LOCALIZATION SIGNAL (NLS):
   - Short peptide sequence rich in K and R
   - Directs the protein to the nucleus via importin pathway
   - ADNP must be in the nucleus to function as a transcription factor
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from src.common.constants import (
    ADNP_ZINC_FINGERS,
    ADNP_HOMEOBOX,
    ADNP_NLS,
    NAP_PEPTIDE,
    NAP_START_POSITION,
)
from src.common.logging import get_logger
from src.common.types import ProteinDomain

logger = get_logger(__name__)


# =============================================================================
# ZINC FINGER C2H2 PATTERN
# =============================================================================
# The canonical C2H2 zinc finger has this structure:
#   -C- X(2-4) -C- X(12) -H- X(3-5) -H-
# Where:
#   C = Cysteine, H = Histidine
#   X(n) = any amino acid, repeated n times
#
# The two C's and two H's coordinate a Zn²⁺ ion, creating a "finger"
# structure that inserts into the major groove of DNA.

# Regex pattern for C2H2 zinc finger
# This is deliberately strict to avoid false positives
C2H2_PATTERN = re.compile(
    r"C[A-Z]{2,4}C[A-Z]{10,14}H[A-Z]{3,5}H"
)

# More permissive pattern (catches degenerate zinc fingers)
C2H2_RELAXED_PATTERN = re.compile(
    r"C[A-Z]{1,6}C[A-Z]{8,16}H[A-Z]{2,7}H"
)


def detect_zinc_fingers(
    sequence: str,
    strict: bool = True,
) -> List[ProteinDomain]:
    """
    Detect C2H2 zinc finger domains in a protein sequence.

    Args:
        sequence: Protein sequence string.
        strict: If True, use the strict C2H2 consensus pattern.
                If False, use a relaxed pattern that catches variants.

    Returns:
        List of ProteinDomain objects for each detected zinc finger.
    """
    pattern = C2H2_PATTERN if strict else C2H2_RELAXED_PATTERN
    domains = []

    for i, match in enumerate(pattern.finditer(sequence)):
        start = match.start() + 1  # Convert to 1-indexed
        end = match.end()           # Already exclusive → now inclusive (1-indexed)
        domains.append(ProteinDomain(
            name=f"Zinc finger C2H2 #{i + 1}",
            start=start,
            end=end,
            domain_type="zinc_finger_c2h2",
            description=(
                f"C2H2 zinc finger domain at positions {start}-{end}. "
                f"Coordinates Zn²⁺ via 2 Cys and 2 His residues. "
                f"Mutations in Cys/His residues destroy zinc coordination."
            ),
        ))

    logger.info("Detected %d zinc finger domains (strict=%s)", len(domains), strict)
    return domains


def detect_homeobox(sequence: str) -> Optional[ProteinDomain]:
    """
    Detect a homeobox domain in a protein sequence.

    The homeobox domain is ~60 amino acids and forms a characteristic
    helix-turn-helix (HTH) DNA-binding motif. It's highly conserved
    across species.

    The key features of a homeobox:
    - ~60 amino acids
    - Helix 1 (recognition helix) contacts DNA
    - Helix 3 (stabilizing helix) lies in the major groove
    - Rich in positively charged residues (K, R) for DNA binding

    Args:
        sequence: Protein sequence string.

    Returns:
        ProteinDomain if found, None otherwise.
    """
    # Homeobox consensus pattern (simplified)
    # Real homeobox detection uses HMMs (like Pfam PF00046)
    # This regex captures the key features:
    # Helix 1 (positions 10-22), Turn (23-27), Helix 2 (28-39),
    # Turn (40-42), Helix 3 (43-58, recognition helix)
    #
    # We look for the characteristic pattern of alternating
    # hydrophobic and charged residues with conserved positions

    # Known ADNP homeobox markers
    # The homeobox has conserved Trp at position 48 (of the domain)
    # and conserved Phe at position 49

    # Simple heuristic: look for a ~60 aa region with high K+R content
    # and a WF(xx)NRR-like motif (conserved in homeobox helix 3)
    window = 60
    best_start = -1
    best_score = 0

    for i in range(len(sequence) - window + 1):
        region = sequence[i:i + window]
        # Score based on homeobox features
        score = 0
        kr_content = sum(1 for aa in region if aa in "KR") / window
        score += kr_content * 10  # Positively charged residues

        # Check for conserved positions
        if "W" in region[40:55] and "F" in region[40:55]:
            score += 5  # Conserved WF in helix 3
        if "R" in region[45:60]:
            score += 3
        # Hydrophobic core
        hydrophobic = sum(1 for aa in region[5:25] if aa in "LVIFMAW") / 20
        score += hydrophobic * 5

        if score > best_score:
            best_score = score
            best_start = i

    if best_score > 10:  # Threshold for positive detection
        start = best_start + 1  # 1-indexed
        end = start + window - 1
        return ProteinDomain(
            name="Homeobox domain",
            start=start,
            end=end,
            domain_type="homeobox",
            description=(
                f"Homeobox DNA-binding domain at positions {start}-{end}. "
                f"Contains helix-turn-helix (HTH) motif. "
                f"Critical for ADNP's transcription factor activity. "
                f"Score: {best_score:.1f}"
            ),
        )
    return None


def detect_nls(sequence: str) -> List[ProteinDomain]:
    """
    Detect Nuclear Localization Signals (NLS).

    NLS are short peptide sequences (typically 4-8 residues) rich in
    positively charged amino acids (K, R) that direct proteins to the
    nucleus via the importin pathway.

    Types:
    1. Monopartite NLS: Single cluster of K/R (e.g., KKKRKV - SV40 NLS)
    2. Bipartite NLS: Two clusters separated by ~10 aa linker

    Args:
        sequence: Protein sequence string.

    Returns:
        List of ProteinDomain objects for detected NLS.
    """
    domains = []

    # Pattern 1: Monopartite (4+ consecutive K/R)
    mono_pattern = re.compile(r"[KR]{4,}")
    for match in mono_pattern.finditer(sequence):
        start = match.start() + 1
        end = match.end()
        domains.append(ProteinDomain(
            name=f"NLS (monopartite)",
            start=start,
            end=end,
            domain_type="nls_monopartite",
            description=f"Monopartite nuclear localization signal: {match.group()}",
        ))

    # Pattern 2: Bipartite (2 clusters of 2+ K/R, separated by 10-12 aa)
    bipartite_pattern = re.compile(r"([KR]{2,})[A-Z]{10,12}([KR]{3,})")
    for match in bipartite_pattern.finditer(sequence):
        start = match.start() + 1
        end = match.end()
        domains.append(ProteinDomain(
            name="NLS (bipartite)",
            start=start,
            end=end,
            domain_type="nls_bipartite",
            description=(
                f"Bipartite nuclear localization signal. "
                f"Cluster 1: {match.group(1)}, Cluster 2: {match.group(2)}"
            ),
        ))

    return domains


def detect_all_domains(
    sequence: str,
    gene_name: str = "ADNP",
) -> List[ProteinDomain]:
    """
    Run complete domain detection on a protein sequence.

    For ADNP, also checks known domain positions.

    Args:
        sequence: Protein sequence string.
        gene_name: Gene name for specialized detection.

    Returns:
        List of all detected domains, sorted by start position.
    """
    all_domains: List[ProteinDomain] = []

    # Zinc fingers
    zf_domains = detect_zinc_fingers(sequence, strict=True)
    if not zf_domains:
        zf_domains = detect_zinc_fingers(sequence, strict=False)
    all_domains.extend(zf_domains)

    # Homeobox
    hbox = detect_homeobox(sequence)
    if hbox:
        all_domains.append(hbox)

    # NLS
    nls_domains = detect_nls(sequence)
    all_domains.extend(nls_domains)

    # NAP peptide (ADNP-specific)
    nap_pos = sequence.find(NAP_PEPTIDE)
    if nap_pos != -1:
        all_domains.append(ProteinDomain(
            name="NAP neuroprotective peptide",
            start=nap_pos + 1,
            end=nap_pos + len(NAP_PEPTIDE),
            domain_type="nap_peptide",
            description=(
                f"NAP octapeptide (NAPVSIPQ) at positions {nap_pos + 1}-{nap_pos + 8}. "
                f"Neuroprotective peptide derived from ADNP. "
                f"In clinical trials as CP201/davunetide for neurodegeneration."
            ),
        ))

    # For ADNP, also use known domain positions as reference
    if gene_name == "ADNP" and len(sequence) >= 1000:
        logger.info(
            "Using known ADNP domain positions for reference "
            "(protein length %d, expected 1102)", len(sequence)
        )
        # Verify known zinc finger positions
        for i, (zf_start, zf_end) in enumerate(ADNP_ZINC_FINGERS):
            if zf_start <= len(sequence) and zf_end <= len(sequence):
                # Check if we already detected this zinc finger
                already_found = any(
                    d.domain_type == "zinc_finger_c2h2"
                    and abs(d.start - zf_start) < 10
                    for d in all_domains
                )
                if not already_found:
                    all_domains.append(ProteinDomain(
                        name=f"Zinc finger C2H2 #{i + 1} (reference)",
                        start=zf_start,
                        end=zf_end,
                        domain_type="zinc_finger_c2h2",
                        description=(
                            f"Known ADNP zinc finger at {zf_start}-{zf_end} "
                            f"(from UniProt Q9NQI0). Not detected by pattern matching — "
                            f"may indicate a variant or degenerate finger."
                        ),
                    ))

    # Sort by position
    all_domains.sort(key=lambda d: d.start)
    logger.info("Total domains detected: %d", len(all_domains))
    return all_domains


def check_mutation_in_domain(
    position: int,
    domains: List[ProteinDomain],
) -> Optional[ProteinDomain]:
    """
    Check if a mutation position falls within any known domain.

    This is critical for assessing pathogenicity:
    - Mutations in zinc finger Cys/His → almost always pathogenic
    - Mutations in homeobox → likely affects DNA binding
    - Mutations in NAP peptide → may impair neuroprotection
    - Mutations outside domains → may or may not be pathogenic

    Args:
        position: 1-indexed amino acid position.
        domains: List of detected domains.

    Returns:
        The domain containing the position, or None if outside all domains.
    """
    for domain in domains:
        if domain.contains_position(position):
            return domain
    return None
