"""
ADNP BioML Platform — Biological & Computational Constants
============================================================
Every constant here has a biological reason for existing.
If you change any value, you must understand the biological consequence.

DESIGN DECISION:
We define constants as module-level variables (not in a class) because they are
true constants — immutable, globally relevant, and used across the entire codebase.
Wrapping them in a class adds no value and makes imports verbose.

BIOLOGICAL REFERENCE:
- Amino acid properties: Kyte & Doolittle (1982), Lehninger Principles of Biochemistry
- Molecular weights: NIST Standard Reference Database
- Standard genetic code: NCBI Taxonomy (transl_table=1)
"""

from typing import Dict, FrozenSet, List, Tuple

# =============================================================================
# THE 20 STANDARD AMINO ACIDS
# =============================================================================
# Why this order? Alphabetical by single-letter code.
# Every feature engineering module MUST use this exact ordering to ensure
# consistency across AAC, DPC, and physicochemical features.

AMINO_ACIDS: str = "ACDEFGHIKLMNPQRSTVWY"
AMINO_ACID_LIST: List[str] = list(AMINO_ACIDS)
NUM_AMINO_ACIDS: int = 20

# Three-letter to one-letter mapping
# WHY: FASTA files and PDB files use different conventions.
# ClinVar reports mutations in three-letter codes (e.g., p.Tyr719Ter).
THREE_TO_ONE: Dict[str, str] = {
    "Ala": "A", "Cys": "C", "Asp": "D", "Glu": "E", "Phe": "F",
    "Gly": "G", "His": "H", "Ile": "I", "Lys": "K", "Leu": "L",
    "Met": "M", "Asn": "N", "Pro": "P", "Gln": "Q", "Arg": "R",
    "Ser": "S", "Thr": "T", "Val": "V", "Trp": "W", "Tyr": "Y",
    "Ter": "*",  # Stop/termination
}

ONE_TO_THREE: Dict[str, str] = {v: k for k, v in THREE_TO_ONE.items() if v != "*"}
ONE_TO_THREE["*"] = "Ter"

# =============================================================================
# AMINO ACID PHYSICOCHEMICAL PROPERTIES
# =============================================================================
# These drive the physicochemical feature engineering module.
# Every number here is from peer-reviewed literature.

# Kyte-Doolittle Hydrophobicity Scale (1982)
# WHY: Hydrophobicity is the #1 predictor of protein folding.
# Mutations that change hydrophobicity dramatically (e.g., Ile→Asp)
# almost always affect protein structure and function.
HYDROPHOBICITY: Dict[str, float] = {
    "A":  1.8, "C":  2.5, "D": -3.5, "E": -3.5, "F":  2.8,
    "G": -0.4, "H": -3.2, "I":  4.5, "K": -3.9, "L":  3.8,
    "M":  1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V":  4.2, "W": -0.9, "Y": -1.3,
}

# Molecular Weight (Daltons) — average isotopic mass of each amino acid residue
# WHY: Total molecular weight affects protein mobility, sedimentation, and
# mass spectrometry identification. Large MW changes from mutations can
# indicate structural problems.
MOLECULAR_WEIGHT: Dict[str, float] = {
    "A":  89.09, "C": 121.16, "D": 133.10, "E": 147.13, "F": 165.19,
    "G":  75.03, "H": 155.16, "I": 131.17, "K": 146.19, "L": 131.17,
    "M": 149.21, "N": 132.12, "P": 115.13, "Q": 146.15, "R": 174.20,
    "S": 105.09, "T": 119.12, "V": 117.15, "W": 204.23, "Y": 181.19,
}

# Charge at physiological pH (7.4)
# WHY: Charged residues form salt bridges that stabilize protein structure.
# Mutations that neutralize charges (e.g., Asp→Asn, losing negative charge)
# can disrupt critical ionic interactions. ADNP zinc finger domains depend
# heavily on charged residues to coordinate zinc ions.
CHARGE: Dict[str, float] = {
    "A":  0.0, "C":  0.0, "D": -1.0, "E": -1.0, "F":  0.0,
    "G":  0.0, "H":  0.1, "I":  0.0, "K":  1.0, "L":  0.0,
    "M":  0.0, "N":  0.0, "P":  0.0, "Q":  0.0, "R":  1.0,
    "S":  0.0, "T":  0.0, "V":  0.0, "W":  0.0, "Y":  0.0,
}

# Amino acid volume (Å³) — Zamyatnin (1972)
# WHY: Volume changes from mutations affect packing in the protein core.
# A large-to-small substitution (e.g., Trp→Gly) creates a cavity.
# A small-to-large substitution creates a steric clash.
VOLUME: Dict[str, float] = {
    "A":  88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9,
    "G":  60.1, "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7,
    "M": 162.9, "N": 114.1, "P": 112.7, "Q": 143.8, "R": 173.4,
    "S":  89.0, "T": 116.1, "V": 140.0, "W": 227.8, "Y": 193.6,
}

# Polarity — Grantham (1974)
POLARITY: Dict[str, float] = {
    "A":  8.1, "C":  5.5, "D": 13.0, "E": 12.3, "F":  5.2,
    "G":  9.0, "H": 10.4, "I":  5.2, "K": 11.3, "L":  4.9,
    "M":  5.7, "N": 11.6, "P":  8.0, "Q": 10.5, "R": 10.5,
    "S":  9.2, "T":  8.6, "V":  5.9, "W":  5.4, "Y":  6.2,
}

# Secondary structure propensities — Chou-Fasman (1978)
# Values > 1.0 indicate preference for that structure type
HELIX_PROPENSITY: Dict[str, float] = {
    "A": 1.42, "C": 0.70, "D": 1.01, "E": 1.51, "F": 1.13,
    "G": 0.57, "H": 1.00, "I": 1.08, "K": 1.16, "L": 1.21,
    "M": 1.45, "N": 0.67, "P": 0.57, "Q": 1.11, "R": 0.98,
    "S": 0.77, "T": 0.83, "V": 1.06, "W": 1.08, "Y": 0.69,
}

SHEET_PROPENSITY: Dict[str, float] = {
    "A": 0.83, "C": 1.19, "D": 0.54, "E": 0.37, "F": 1.38,
    "G": 0.75, "H": 0.87, "I": 1.60, "K": 0.74, "L": 1.30,
    "M": 1.05, "N": 0.89, "P": 0.55, "Q": 1.10, "R": 0.93,
    "S": 0.75, "T": 1.19, "V": 1.70, "W": 1.37, "Y": 1.47,
}

# =============================================================================
# DNA / RNA CONSTANTS
# =============================================================================

DNA_BASES: FrozenSet[str] = frozenset("ATCG")
RNA_BASES: FrozenSet[str] = frozenset("AUCG")
DNA_AMBIGUITY_CODES: FrozenSet[str] = frozenset("ATCGRYSWKMBDHVN")

# Complement mapping for DNA
DNA_COMPLEMENT: Dict[str, str] = {
    "A": "T", "T": "A", "C": "G", "G": "C",
    # Ambiguity codes
    "R": "Y", "Y": "R", "S": "S", "W": "W",
    "K": "M", "M": "K", "B": "V", "V": "B",
    "D": "H", "H": "D", "N": "N",
}

RNA_COMPLEMENT: Dict[str, str] = {
    "A": "U", "U": "A", "C": "G", "G": "C",
}

# =============================================================================
# ADNP-SPECIFIC BIOLOGICAL CONSTANTS
# =============================================================================
# These are curated from UniProt Q9NQI0 and published literature on ADNP.

# The NAP peptide: an 8-amino-acid neuroprotective peptide derived from ADNP.
# This is the most clinically significant motif in ADNP — it's in clinical
# trials as CP201/davunetide for neurodegenerative diseases.
# Position: residues 354-361 in the canonical ADNP protein (1-indexed)
NAP_PEPTIDE: str = "NAPVSIPQ"
NAP_START_POSITION: int = 354   # 1-indexed position in ADNP protein

# ADNP zinc finger domains (C2H2 type)
# ADNP has 9 zinc fingers. Each zinc finger coordinates a Zn²⁺ ion using
# 2 cysteine and 2 histidine residues (C2H2 pattern).
# Mutations in these domains disrupt DNA binding → loss of chromatin
# remodeling → neurodevelopmental defects.
# Format: (start, end) positions, 1-indexed
ADNP_ZINC_FINGERS: List[Tuple[int, int]] = [
    (99, 121),    # ZF1
    (127, 149),   # ZF2
    (155, 177),   # ZF3
    (478, 500),   # ZF4
    (506, 528),   # ZF5
    (534, 556),   # ZF6
    (562, 584),   # ZF7
    (590, 612),   # ZF8
    (618, 640),   # ZF9
]

# ADNP homeobox domain
# The homeobox is a DNA-binding domain that controls gene expression.
# ADNP's homeobox is critical for its role in brain development.
ADNP_HOMEOBOX: Tuple[int, int] = (430, 490)

# Nuclear localization signal — directs the protein to the nucleus
ADNP_NLS: Tuple[int, int] = (732, 746)

# Disease: Helsmoortel–Van der Aa syndrome (HVDAS)
# Caused by de novo heterozygous mutations in ADNP.
# Most common mutation: p.Tyr719* (nonsense, creates premature stop codon)
# The syndrome causes intellectual disability, autism spectrum features,
# speech delay, motor delay, and distinctive facial features.
HVDAS_HOTSPOT_MUTATIONS: List[str] = [
    "p.Tyr719*",      # Most common — ~30% of all HVDAS cases
    "p.Arg730*",       # Second most common
    "p.Lys408Valfs*31",  # Frameshift
    "p.Ala578Profs*26",  # Frameshift
    "p.His690Profs*41",  # Frameshift
]

# Grantham score thresholds for classifying amino acid substitutions
# Grantham (1974) Science 185:862-864
# WHY: The Grantham score quantifies the biochemical distance between
# two amino acids based on composition, polarity, and volume.
# Used to classify mutations as conservative vs radical.
GRANTHAM_CONSERVATIVE_THRESHOLD: int = 60
GRANTHAM_MODERATELY_CONSERVATIVE_THRESHOLD: int = 100
GRANTHAM_MODERATELY_RADICAL_THRESHOLD: int = 150
# Above 150 → radical substitution (almost always damaging)

# =============================================================================
# COMPUTATIONAL CONSTANTS
# =============================================================================

# BLOSUM62 substitution matrix — the most widely used matrix for
# protein sequence alignment. Derived from blocks of aligned sequences
# with ≥62% identity.
# WHY BLOSUM62 and not BLOSUM80 or PAM250?
# BLOSUM62 is the default for BLAST and most alignment tools because
# it works well for proteins with moderate sequence similarity (the
# most common scenario). BLOSUM80 is for closely related proteins,
# PAM250 for distantly related ones.
BLOSUM62: Dict[Tuple[str, str], int] = {}

# We'll populate this from a data file or inline matrix in alignment.py
# to keep this constants file clean.

# Random seeds for reproducibility
DEFAULT_SEED: int = 42

# Cross-validation
DEFAULT_CV_FOLDS: int = 5

# Feature dimensions
AAC_FEATURES: int = 20    # 20 amino acids
DPC_FEATURES: int = 400   # 20 × 20 dipeptide combinations
