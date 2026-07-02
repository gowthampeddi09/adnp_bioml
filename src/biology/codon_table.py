"""
ADNP BioML — Standard Genetic Code (Codon Table)
==================================================
The complete mapping from RNA codons to amino acids.

BIOLOGY LESSON — THE CENTRAL DOGMA:
DNA → (transcription) → mRNA → (translation) → Protein

Translation reads mRNA in triplets called CODONS. Each codon maps to
exactly one amino acid (or a stop signal). There are 64 possible codons
(4³ = 64) encoding 20 amino acids + 3 stop signals. This means the
genetic code is DEGENERATE — multiple codons can encode the same amino
acid (e.g., both GCU and GCC encode Alanine).

WHY THIS MATTERS FOR ADNP:
- The most common ADNP mutation (p.Tyr719*) is a NONSENSE mutation:
  the codon for Tyrosine (UAC or UAU) changes to a STOP codon (UAA, UAG, or UGA).
  This truncates the protein at position 719, cutting off ~35% of it.
- SILENT mutations change the codon but NOT the amino acid (e.g., GCU→GCC,
  both Alanine). These are usually benign but can affect mRNA stability
  and translation speed through CODON USAGE BIAS.

CODON TABLE SOURCE:
NCBI Taxonomy Database, Translation Table 1 (Standard Code)
https://www.ncbi.nlm.nih.gov/Taxonomy/Utils/wprintgc.cgi?chapter=tgencodes#SG1
"""

from typing import Dict, List, Optional, Set


# =============================================================================
# THE STANDARD GENETIC CODE
# =============================================================================
# Maps RNA codons (3 nucleotides) to single-letter amino acid codes.
# "*" represents a STOP codon (also written as "Ter" in three-letter code).
#
# Reading this table:
# - First base is the leftmost nucleotide of the codon
# - The code is read 5' → 3' on the mRNA
# - AUG is the START codon (encodes Methionine AND initiates translation)

CODON_TO_AMINO_ACID: Dict[str, str] = {
    # Phenylalanine (F) — hydrophobic, aromatic
    "UUU": "F", "UUC": "F",
    # Leucine (L) — hydrophobic, the most common amino acid
    "UUA": "L", "UUG": "L", "CUU": "L", "CUC": "L", "CUA": "L", "CUG": "L",
    # Isoleucine (I) — hydrophobic
    "AUU": "I", "AUC": "I", "AUA": "I",
    # Methionine (M) — START codon; also hydrophobic
    "AUG": "M",
    # Valine (V) — hydrophobic
    "GUU": "V", "GUC": "V", "GUA": "V", "GUG": "V",
    # Serine (S) — polar, uncharged; note: 6 codons (most degenerate)
    "UCU": "S", "UCC": "S", "UCA": "S", "UCG": "S", "AGU": "S", "AGC": "S",
    # Proline (P) — creates kinks in protein backbone
    "CCU": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    # Threonine (T) — polar, uncharged
    "ACU": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    # Alanine (A) — small, hydrophobic
    "GCU": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    # Tyrosine (Y) — aromatic, polar; Y719* is the key ADNP mutation
    "UAU": "Y", "UAC": "Y",
    # STOP codons — signal translation termination
    "UAA": "*", "UAG": "*", "UGA": "*",
    # Histidine (H) — positively charged at low pH; part of zinc finger C2H2 motif
    "CAU": "H", "CAC": "H",
    # Glutamine (Q) — polar, uncharged; Q in the NAP peptide (NAPVSIPQ)
    "CAA": "Q", "CAG": "Q",
    # Asparagine (N) — polar, uncharged; N in the NAP peptide
    "AAU": "N", "AAC": "N",
    # Lysine (K) — positively charged
    "AAA": "K", "AAG": "K",
    # Aspartic acid (D) — negatively charged
    "GAU": "D", "GAC": "D",
    # Glutamic acid (E) — negatively charged
    "GAA": "E", "GAG": "E",
    # Cysteine (C) — forms disulfide bonds; part of zinc finger C2H2 motif
    "UGU": "C", "UGC": "C",
    # Tryptophan (W) — largest amino acid, only 1 codon (least degenerate)
    "UGG": "W",
    # Arginine (R) — positively charged; 6 codons
    "CGU": "R", "CGC": "R", "CGA": "R", "CGG": "R", "AGA": "R", "AGG": "R",
    # Glycine (G) — smallest amino acid, very flexible
    "GGU": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# Reverse mapping: amino acid → list of codons
AMINO_ACID_TO_CODONS: Dict[str, List[str]] = {}
for _codon, _aa in CODON_TO_AMINO_ACID.items():
    AMINO_ACID_TO_CODONS.setdefault(_aa, []).append(_codon)

# Start and stop codons
START_CODON: str = "AUG"
STOP_CODONS: Set[str] = {"UAA", "UAG", "UGA"}

# Stop codon names (useful for reports)
STOP_CODON_NAMES: Dict[str, str] = {
    "UAA": "Ochre",
    "UAG": "Amber",
    "UGA": "Opal (or Umber)",
}


# =============================================================================
# CODON USAGE BIAS
# =============================================================================
# Not all synonymous codons are used equally. Homo sapiens has a preference
# for certain codons. This affects translation speed and mRNA stability.
#
# Source: Codon Usage Database (Kazusa) for Homo sapiens
# https://www.kazusa.or.jp/codon/cgi-bin/showcodon.cgi?species=9606
#
# Values are per-thousand usage frequencies.

HUMAN_CODON_USAGE: Dict[str, float] = {
    "UUU": 17.6, "UUC": 20.3, "UUA":  7.7, "UUG": 12.9,
    "CUU": 13.2, "CUC": 19.6, "CUA":  7.2, "CUG": 39.6,
    "AUU": 16.0, "AUC": 20.8, "AUA":  7.5, "AUG": 22.0,
    "GUU": 11.0, "GUC": 14.5, "GUA":  7.1, "GUG": 28.1,
    "UCU": 15.2, "UCC": 17.7, "UCA": 12.2, "UCG":  4.4,
    "CCU": 17.5, "CCC": 19.8, "CCA": 16.9, "CCG":  6.9,
    "ACU": 13.1, "ACC": 18.9, "ACA": 15.1, "ACG":  6.1,
    "GCU": 18.4, "GCC": 27.7, "GCA": 15.8, "GCG":  7.4,
    "UAU": 12.2, "UAC": 15.3, "UAA":  1.0, "UAG":  0.8,
    "CAU": 10.9, "CAC": 15.1, "CAA": 12.3, "CAG": 34.2,
    "AAU": 17.0, "AAC": 19.1, "AAA": 24.4, "AAG": 31.9,
    "GAU": 21.8, "GAC": 25.1, "GAA": 29.0, "GAG": 39.6,
    "UGU": 10.6, "UGC": 12.6, "UGA":  1.6, "UGG": 13.2,
    "CGU":  4.5, "CGC": 10.4, "CGA":  6.2, "CGG": 11.4,
    "AGU": 12.1, "AGC": 19.5, "AGA": 12.2, "AGG": 12.0,
    "GGU": 10.8, "GGC": 22.2, "GGA": 16.5, "GGG": 16.5,
}


def translate_codon(codon: str) -> str:
    """
    Translate a single RNA codon to its amino acid.

    Args:
        codon: Three-letter RNA codon (e.g., "AUG").

    Returns:
        Single-letter amino acid code, or "*" for stop codons.

    Raises:
        ValueError: If codon is invalid.

    Example:
        >>> translate_codon("AUG")
        'M'
        >>> translate_codon("UAA")
        '*'
    """
    codon = codon.upper().replace("T", "U")  # Handle DNA codons too
    if len(codon) != 3:
        raise ValueError(f"Codon must be 3 nucleotides, got {len(codon)}: '{codon}'")
    if codon not in CODON_TO_AMINO_ACID:
        raise ValueError(f"Invalid codon: '{codon}'. Must contain only A, U, C, G.")
    return CODON_TO_AMINO_ACID[codon]


def get_synonymous_codons(amino_acid: str) -> List[str]:
    """
    Get all codons that encode a given amino acid.

    Args:
        amino_acid: Single-letter amino acid code.

    Returns:
        List of RNA codons encoding that amino acid.

    Example:
        >>> get_synonymous_codons("L")
        ['UUA', 'UUG', 'CUU', 'CUC', 'CUA', 'CUG']
    """
    amino_acid = amino_acid.upper()
    if amino_acid not in AMINO_ACID_TO_CODONS:
        raise ValueError(f"Unknown amino acid: '{amino_acid}'")
    return AMINO_ACID_TO_CODONS[amino_acid]


def is_start_codon(codon: str) -> bool:
    """Check if a codon is the start codon (AUG)."""
    return codon.upper().replace("T", "U") == START_CODON


def is_stop_codon(codon: str) -> bool:
    """Check if a codon is a stop codon (UAA, UAG, UGA)."""
    return codon.upper().replace("T", "U") in STOP_CODONS


def get_degeneracy(amino_acid: str) -> int:
    """
    Get the codon degeneracy for an amino acid.

    Degeneracy = number of codons encoding the same amino acid.
    Met and Trp have degeneracy 1 (unique codons).
    Leu, Ser, and Arg have degeneracy 6 (most degenerate).

    WHY THIS MATTERS:
    Amino acids with high degeneracy are more tolerant of silent
    mutations (synonymous substitutions). A mutation in the third
    codon position of a 6-fold degenerate amino acid is almost
    certainly silent and benign.
    """
    return len(get_synonymous_codons(amino_acid))


def get_preferred_codon(amino_acid: str) -> str:
    """
    Get the most frequently used codon for an amino acid in humans.

    Uses the Homo sapiens codon usage table. The preferred codon
    is the one with the highest per-thousand usage frequency.

    WHY THIS MATTERS:
    When back-translating a protein sequence to DNA (for gene synthesis
    or analysis), using the preferred codons ensures the sequence
    resembles naturally occurring human genes.
    """
    codons = get_synonymous_codons(amino_acid)
    return max(codons, key=lambda c: HUMAN_CODON_USAGE.get(c, 0))
