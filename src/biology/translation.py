"""
ADNP BioML — mRNA Translation
================================
mRNA → Protein (amino acid sequence)

BIOLOGY LESSON — TRANSLATION:
Translation is the process of reading mRNA by the ribosome to produce
a protein (polypeptide chain).

THE PROCESS:
1. INITIATION: The ribosome binds to the mRNA and scans for the first
   AUG (start codon). This AUG always encodes Methionine — that's why
   every protein starts with Met (though it's often cleaved later).

2. ELONGATION: The ribosome reads the mRNA in triplets (codons), 5'→3'.
   Each codon specifies one amino acid. The protein chain grows from
   N-terminus (first amino acid) to C-terminus (last amino acid).

3. TERMINATION: When the ribosome encounters a STOP codon (UAA, UAG, or UGA),
   it releases the completed protein chain.

READING FRAME:
The reading frame determines how the mRNA is divided into codons.
Starting from position 0: [AUG][GCU][UAC]...  ← Frame 1
Starting from position 1: A[UGG][CUA][C...    ← Frame 2
Starting from position 2: AU[GGC][UAC]...     ← Frame 3

A SINGLE nucleotide insertion or deletion (indel) shifts the reading frame,
changing EVERY downstream codon → FRAMESHIFT MUTATION → usually catastrophic.

WHY THIS MATTERS FOR ADNP:
- The most common ADNP mutation (p.Tyr719*) is a NONSENSE mutation:
  UAC (Tyr) → UAA (Stop). This truncates the protein at position 719.
- Frameshift mutations (e.g., p.Lys408Valfs*31) shift the reading frame
  and create a premature stop codon 31 codons later.
- The full ADNP protein is 1102 amino acids. Losing even 35% of it
  (from p.Tyr719*) destroys function because the C-terminal half
  contains critical zinc finger domains.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from src.biology.codon_table import (
    CODON_TO_AMINO_ACID,
    STOP_CODONS,
    START_CODON,
    is_start_codon,
    is_stop_codon,
    get_preferred_codon,
)
from src.common.logging import get_logger

logger = get_logger(__name__)


def translate(
    mrna: str,
    to_stop: bool = True,
    start_at_aug: bool = True,
) -> str:
    """
    Translate an mRNA sequence to a protein sequence.

    This is the CORE function of the translation module.
    It reads the mRNA in triplets and produces amino acids.

    Args:
        mrna: mRNA sequence (using U, not T). Can also accept DNA (T→U auto).
        to_stop: If True, stop at the first stop codon.
                 If False, translate the entire sequence (replacing stops with *).
        start_at_aug: If True, scan for the first AUG and start there.
                      If False, start translating from position 0.

    Returns:
        Protein sequence as a string of single-letter amino acid codes.

    Raises:
        ValueError: If sequence is empty or no start codon found.

    Example:
        >>> translate("AUGCGAUCGUAA")
        'MRS'
        >>> translate("NNAUGCGAUCGUAANN", start_at_aug=True)
        'MRS'
    """
    # Handle DNA input (T → U conversion)
    seq = mrna.upper().replace("T", "U")

    # Strip any cap notation
    if seq.startswith("M7G-"):
        seq = seq[4:]

    # Strip any poly-A tail (runs of >10 A's at the end)
    while seq.endswith("A" * 20):
        seq = seq[:-20]

    if len(seq) == 0:
        raise ValueError("mRNA sequence is empty after processing.")

    # Find start codon
    start_pos = 0
    if start_at_aug:
        start_pos = seq.find(START_CODON)
        if start_pos == -1:
            raise ValueError(
                "No AUG start codon found in the mRNA sequence. "
                "Cannot initiate translation without a start codon. "
                "Check if the sequence is in the correct reading frame."
            )

    # Translate codon by codon
    protein = []
    for i in range(start_pos, len(seq) - 2, 3):
        codon = seq[i:i + 3]

        if len(codon) < 3:
            break  # Incomplete codon at the end

        if codon in CODON_TO_AMINO_ACID:
            aa = CODON_TO_AMINO_ACID[codon]
            if aa == "*" and to_stop:
                break  # Stop codon reached
            protein.append(aa)
        elif "N" in codon:
            protein.append("X")  # Unknown amino acid (ambiguous codon)
        else:
            logger.warning("Unrecognized codon '%s' at position %d, inserting X", codon, i)
            protein.append("X")

    result = "".join(protein)
    logger.info("Translated %d nt mRNA → %d aa protein", len(seq), len(result))
    return result


def translate_all_frames(mrna: str) -> Dict[str, str]:
    """
    Translate an mRNA in all 3 forward reading frames.

    WHY ALL 3 FRAMES?
    If you don't know which reading frame is correct (e.g., you have
    a raw mRNA fragment without context), you need to check all 3.
    The correct frame will produce the longest protein without internal stops.

    For ADNP, we know the frame (starts at the AUG), but this function
    is useful for analyzing unknown sequences.

    Args:
        mrna: mRNA sequence.

    Returns:
        Dictionary mapping frame name ("+1", "+2", "+3") to protein sequence.
    """
    seq = mrna.upper().replace("T", "U")
    frames = {}

    for frame in range(3):
        protein = []
        for i in range(frame, len(seq) - 2, 3):
            codon = seq[i:i + 3]
            if len(codon) == 3 and codon in CODON_TO_AMINO_ACID:
                protein.append(CODON_TO_AMINO_ACID[codon])
        frames[f"+{frame + 1}"] = "".join(protein)

    return frames


def find_all_orfs_in_mrna(mrna: str, min_aa_length: int = 30) -> List[Tuple[int, str]]:
    """
    Find all open reading frames in an mRNA sequence.

    An ORF starts with AUG and ends with a stop codon, with no
    internal stop codons. We look in all 3 reading frames.

    Args:
        mrna: mRNA sequence.
        min_aa_length: Minimum protein length in amino acids.

    Returns:
        List of (start_position, protein_sequence) tuples,
        sorted by length (longest first).
    """
    seq = mrna.upper().replace("T", "U")
    orfs = []

    for frame in range(3):
        i = frame
        while i < len(seq) - 2:
            codon = seq[i:i + 3]
            if codon == START_CODON:
                # Start translating
                protein = ["M"]
                j = i + 3
                while j < len(seq) - 2:
                    c = seq[j:j + 3]
                    if len(c) < 3:
                        break
                    if c in STOP_CODONS:
                        if len(protein) >= min_aa_length:
                            orfs.append((i, "".join(protein)))
                        break
                    protein.append(CODON_TO_AMINO_ACID.get(c, "X"))
                    j += 3
                i = j + 3  # Continue after stop
            else:
                i += 3

    # Sort by length, longest first
    orfs.sort(key=lambda x: len(x[1]), reverse=True)
    return orfs


def back_translate(
    protein: str,
    use_preferred_codons: bool = True,
) -> str:
    """
    Convert a protein sequence back to an mRNA sequence.

    WHY BACK-TRANSLATE?
    1. Gene synthesis: Design DNA for cloning a known protein
    2. Analysis: Compare codon usage of mutant vs wildtype
    3. Simulation: Generate DNA sequences for testing

    The genetic code is DEGENERATE (multiple codons per amino acid),
    so back-translation requires choosing ONE codon per amino acid.

    Args:
        protein: Protein sequence (single-letter amino acid codes).
        use_preferred_codons: If True, use the most common human codons.
                              If False, use the first codon alphabetically.

    Returns:
        mRNA sequence.

    Example:
        >>> back_translate("MRS")
        'AUGCGAAGC'  # Using human preferred codons
    """
    mrna_parts = []
    for aa in protein.upper():
        if aa == "*":
            mrna_parts.append("UAA")  # Ochre stop codon (most common)
        elif aa == "X":
            mrna_parts.append("NNN")  # Unknown
        else:
            if use_preferred_codons:
                mrna_parts.append(get_preferred_codon(aa))
            else:
                from src.biology.codon_table import AMINO_ACID_TO_CODONS
                codons = AMINO_ACID_TO_CODONS.get(aa, ["NNN"])
                mrna_parts.append(codons[0])

    return "".join(mrna_parts)


def identify_mutation_effect(
    wildtype_mrna: str,
    mutant_mrna: str,
) -> Dict[str, object]:
    """
    Compare wildtype and mutant mRNA to identify the mutation effect.

    This function:
    1. Translates both mRNAs
    2. Finds where they differ
    3. Classifies the mutation type

    Args:
        wildtype_mrna: Wild-type mRNA sequence.
        mutant_mrna: Mutant mRNA sequence.

    Returns:
        Dictionary with mutation analysis results.
    """
    wt_protein = translate(wildtype_mrna, to_stop=True)
    mut_protein = translate(mutant_mrna, to_stop=True)

    result: Dict[str, object] = {
        "wildtype_length": len(wt_protein),
        "mutant_length": len(mut_protein),
        "length_change": len(mut_protein) - len(wt_protein),
        "is_truncated": len(mut_protein) < len(wt_protein),
    }

    # Find the first position where they differ
    changes = []
    for i in range(min(len(wt_protein), len(mut_protein))):
        if wt_protein[i] != mut_protein[i]:
            changes.append({
                "position": i + 1,  # 1-indexed
                "wildtype_aa": wt_protein[i],
                "mutant_aa": mut_protein[i],
                "type": "nonsense" if mut_protein[i] == "*" else "missense",
            })

    result["amino_acid_changes"] = changes
    result["total_changes"] = len(changes)

    # Classify overall effect
    if len(mut_protein) == 0:
        result["effect"] = "complete_loss"
    elif len(mut_protein) < len(wt_protein) * 0.5:
        result["effect"] = "severe_truncation"
    elif any(c["type"] == "nonsense" for c in changes):
        result["effect"] = "nonsense_mutation"
    elif len(changes) == 0 and len(wt_protein) == len(mut_protein):
        result["effect"] = "silent_or_no_change"
    elif len(changes) == 1:
        result["effect"] = "single_missense"
    elif len(changes) > 1:
        result["effect"] = "multiple_missense_or_frameshift"
    else:
        result["effect"] = "unknown"

    return result
