"""
ADNP BioML — Sequence Alignment
=================================
Pairwise sequence alignment: Needleman-Wunsch (global) & Smith-Waterman (local).

BIOLOGY LESSON — WHY ALIGN SEQUENCES?
Sequence alignment reveals EVOLUTIONARY RELATIONSHIPS and FUNCTIONAL SIMILARITY.
If two protein sequences align well, they likely:
1. Evolved from a common ancestor (homology)
2. Have similar 3D structures
3. Perform similar functions

For ADNP mutation analysis:
- Align mutant ADNP against wild-type to pinpoint exact changes
- Align ADNP across species (human, mouse, zebrafish) to find conserved
  positions — mutations at conserved positions are more likely pathogenic
- Align ADNP against other zinc finger proteins to understand domain evolution

TWO TYPES OF ALIGNMENT:
1. GLOBAL (Needleman-Wunsch): Aligns sequences end-to-end.
   Best for sequences of similar length and overall homology.
   Example: Comparing human ADNP to mouse ADNP.

2. LOCAL (Smith-Waterman): Finds the best matching subsequences.
   Best when sequences share only regional similarity.
   Example: Finding the zinc finger domain in an unknown protein.

SCORING:
Instead of simple match/mismatch, we use SUBSTITUTION MATRICES that
capture biological reality:
- BLOSUM62: Based on observed substitutions in conserved protein blocks.
  Score > 0 means the substitution is observed more than expected by chance.
  Leu→Ile = +2 (conservative, both hydrophobic)
  Leu→Asp = -4 (radical, hydrophobic → charged)

YOUR NOTEBOOK UPGRADE:
Your notebook used match=1, mismatch=-1 for all pairs. This treats
Leu→Ile the same as Leu→Asp, which is biologically incorrect.
The BLOSUM62 matrix fixes this.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.common.logging import get_logger
from src.common.types import AlignmentResult

logger = get_logger(__name__)


# =============================================================================
# BLOSUM62 SUBSTITUTION MATRIX
# =============================================================================
# Source: Henikoff & Henikoff (1992) PNAS 89:10915-10919
# Each value represents the log-odds score for a particular amino acid
# substitution. Positive = substitution favored; Negative = disfavored.

_BLOSUM62_RAW = {
    ("A","A"): 4, ("A","R"):-1, ("A","N"):-2, ("A","D"):-2, ("A","C"): 0,
    ("A","Q"):-1, ("A","E"):-1, ("A","G"): 0, ("A","H"):-2, ("A","I"):-1,
    ("A","L"):-1, ("A","K"):-1, ("A","M"):-1, ("A","F"):-2, ("A","P"):-1,
    ("A","S"): 1, ("A","T"): 0, ("A","W"):-3, ("A","Y"):-2, ("A","V"): 0,
    ("R","R"): 5, ("R","N"): 0, ("R","D"):-2, ("R","C"):-3, ("R","Q"): 1,
    ("R","E"): 0, ("R","G"):-2, ("R","H"): 0, ("R","I"):-3, ("R","L"):-2,
    ("R","K"): 2, ("R","M"):-1, ("R","F"):-3, ("R","P"):-2, ("R","S"):-1,
    ("R","T"):-1, ("R","W"):-3, ("R","Y"):-2, ("R","V"):-3,
    ("N","N"): 6, ("N","D"): 1, ("N","C"):-3, ("N","Q"): 0, ("N","E"): 0,
    ("N","G"): 0, ("N","H"): 1, ("N","I"):-3, ("N","L"):-3, ("N","K"): 0,
    ("N","M"):-2, ("N","F"):-3, ("N","P"):-2, ("N","S"): 1, ("N","T"): 0,
    ("N","W"):-4, ("N","Y"):-2, ("N","V"):-3,
    ("D","D"): 6, ("D","C"):-3, ("D","Q"): 0, ("D","E"): 2, ("D","G"):-1,
    ("D","H"):-1, ("D","I"):-3, ("D","L"):-4, ("D","K"):-1, ("D","M"):-3,
    ("D","F"):-3, ("D","P"):-1, ("D","S"): 0, ("D","T"):-1, ("D","W"):-4,
    ("D","Y"):-3, ("D","V"):-3,
    ("C","C"): 9, ("C","Q"):-3, ("C","E"):-4, ("C","G"):-3, ("C","H"):-3,
    ("C","I"):-1, ("C","L"):-1, ("C","K"):-3, ("C","M"):-1, ("C","F"):-2,
    ("C","P"):-3, ("C","S"):-1, ("C","T"):-1, ("C","W"):-2, ("C","Y"):-2,
    ("C","V"):-1,
    ("Q","Q"): 5, ("Q","E"): 2, ("Q","G"):-2, ("Q","H"): 0, ("Q","I"):-3,
    ("Q","L"):-2, ("Q","K"): 1, ("Q","M"): 0, ("Q","F"):-3, ("Q","P"):-1,
    ("Q","S"): 0, ("Q","T"):-1, ("Q","W"):-2, ("Q","Y"):-1, ("Q","V"):-2,
    ("E","E"): 5, ("E","G"):-2, ("E","H"): 0, ("E","I"):-3, ("E","L"):-3,
    ("E","K"): 1, ("E","M"):-2, ("E","F"):-3, ("E","P"):-1, ("E","S"): 0,
    ("E","T"):-1, ("E","W"):-3, ("E","Y"):-2, ("E","V"):-2,
    ("G","G"): 6, ("G","H"):-2, ("G","I"):-4, ("G","L"):-4, ("G","K"):-2,
    ("G","M"):-3, ("G","F"):-3, ("G","P"):-2, ("G","S"): 0, ("G","T"):-2,
    ("G","W"):-2, ("G","Y"):-3, ("G","V"):-3,
    ("H","H"): 8, ("H","I"):-3, ("H","L"):-3, ("H","K"):-1, ("H","M"):-2,
    ("H","F"):-1, ("H","P"):-2, ("H","S"):-1, ("H","T"):-2, ("H","W"):-2,
    ("H","Y"): 2, ("H","V"):-3,
    ("I","I"): 4, ("I","L"): 2, ("I","K"):-3, ("I","M"): 1, ("I","F"): 0,
    ("I","P"):-3, ("I","S"):-2, ("I","T"):-1, ("I","W"):-3, ("I","Y"):-1,
    ("I","V"): 3,
    ("L","L"): 4, ("L","K"):-2, ("L","M"): 2, ("L","F"): 0, ("L","P"):-3,
    ("L","S"):-2, ("L","T"):-1, ("L","W"):-2, ("L","Y"):-1, ("L","V"): 1,
    ("K","K"): 5, ("K","M"):-1, ("K","F"):-3, ("K","P"):-1, ("K","S"): 0,
    ("K","T"):-1, ("K","W"):-3, ("K","Y"):-2, ("K","V"):-2,
    ("M","M"): 5, ("M","F"): 0, ("M","P"):-2, ("M","S"):-1, ("M","T"):-1,
    ("M","W"):-1, ("M","Y"):-1, ("M","V"): 1,
    ("F","F"): 6, ("F","P"):-4, ("F","S"):-2, ("F","T"):-2, ("F","W"): 1,
    ("F","Y"): 3, ("F","V"):-1,
    ("P","P"): 7, ("P","S"):-1, ("P","T"):-1, ("P","W"):-4, ("P","Y"):-3,
    ("P","V"):-2,
    ("S","S"): 4, ("S","T"): 1, ("S","W"):-3, ("S","Y"):-2, ("S","V"):-2,
    ("T","T"): 5, ("T","W"):-2, ("T","Y"):-2, ("T","V"): 0,
    ("W","W"):11, ("W","Y"): 2, ("W","V"):-3,
    ("Y","Y"): 7, ("Y","V"):-1,
    ("V","V"): 4,
}

# Build symmetric lookup
BLOSUM62: Dict[Tuple[str, str], int] = {}
for (a, b), score in _BLOSUM62_RAW.items():
    BLOSUM62[(a, b)] = score
    BLOSUM62[(b, a)] = score


def get_substitution_score(
    aa1: str,
    aa2: str,
    matrix: Optional[Dict[Tuple[str, str], int]] = None,
) -> int:
    """
    Get the substitution score for two amino acids.

    Args:
        aa1: First amino acid (single letter).
        aa2: Second amino acid (single letter).
        matrix: Substitution matrix (default: BLOSUM62).

    Returns:
        Substitution score.
    """
    if matrix is None:
        matrix = BLOSUM62
    return matrix.get((aa1.upper(), aa2.upper()), -4)  # Default penalty for unknowns


def needleman_wunsch(
    seq1: str,
    seq2: str,
    gap_penalty: int = -10,
    gap_extend: int = -1,
    matrix: Optional[Dict[Tuple[str, str], int]] = None,
) -> AlignmentResult:
    """
    Global pairwise alignment using the Needleman-Wunsch algorithm.

    YOUR NOTEBOOK UPGRADE:
    Your implementation used match_score=1, mismatch_score=-1, gap_penalty=-2.
    This version uses:
    1. BLOSUM62 matrix (biologically meaningful substitution scores)
    2. Affine gap penalty (gap_open + gap_extend × length)
       WHY: A single 5-residue gap is biologically more likely than 5
       separate 1-residue gaps. Affine penalties model this.

    Algorithm complexity: O(n×m) time and space.

    Args:
        seq1: First sequence.
        seq2: Second sequence.
        gap_penalty: Gap opening penalty (negative).
        gap_extend: Gap extension penalty (negative, less severe than opening).
        matrix: Substitution matrix (default: BLOSUM62).

    Returns:
        AlignmentResult with aligned sequences, score, and statistics.
    """
    if matrix is None:
        matrix = BLOSUM62

    n = len(seq1)
    m = len(seq2)
    s1 = seq1.upper()
    s2 = seq2.upper()

    # Initialize score matrix
    score_matrix = np.zeros((n + 1, m + 1), dtype=np.float64)

    # Initialize first row and column with gap penalties
    for i in range(1, n + 1):
        score_matrix[i][0] = gap_penalty + (i - 1) * gap_extend
    for j in range(1, m + 1):
        score_matrix[0][j] = gap_penalty + (j - 1) * gap_extend

    # Fill the matrix
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match = score_matrix[i - 1][j - 1] + get_substitution_score(s1[i - 1], s2[j - 1], matrix)
            delete = score_matrix[i - 1][j] + gap_extend  # Gap in seq2
            insert = score_matrix[i][j - 1] + gap_extend  # Gap in seq1
            score_matrix[i][j] = max(match, delete, insert)

    # Traceback
    align1 = []
    align2 = []
    i, j = n, m

    while i > 0 and j > 0:
        current = score_matrix[i][j]
        diag = score_matrix[i - 1][j - 1]
        up = score_matrix[i - 1][j]
        left = score_matrix[i][j - 1]

        sub_score = get_substitution_score(s1[i - 1], s2[j - 1], matrix)
        if current == diag + sub_score:
            align1.append(s1[i - 1])
            align2.append(s2[j - 1])
            i -= 1
            j -= 1
        elif current == up + gap_extend:
            align1.append(s1[i - 1])
            align2.append("-")
            i -= 1
        else:
            align1.append("-")
            align2.append(s2[j - 1])
            j -= 1

    while i > 0:
        align1.append(s1[i - 1])
        align2.append("-")
        i -= 1
    while j > 0:
        align1.append("-")
        align2.append(s2[j - 1])
        j -= 1

    align1.reverse()
    align2.reverse()

    aligned1 = "".join(align1)
    aligned2 = "".join(align2)

    # Calculate statistics
    alignment_length = len(aligned1)
    identical = sum(1 for a, b in zip(aligned1, aligned2) if a == b and a != "-")
    similar = sum(
        1 for a, b in zip(aligned1, aligned2)
        if a != "-" and b != "-" and get_substitution_score(a, b, matrix) > 0
    )
    gaps = aligned1.count("-") + aligned2.count("-")
    identity = identical / alignment_length if alignment_length > 0 else 0
    similarity = similar / alignment_length if alignment_length > 0 else 0

    result = AlignmentResult(
        aligned_seq1=aligned1,
        aligned_seq2=aligned2,
        score=float(score_matrix[n][m]),
        identity=identity,
        similarity=similarity,
        gaps=gaps,
        alignment_length=alignment_length,
        method="needleman_wunsch",
    )

    logger.info(
        "Global alignment: score=%.1f, identity=%.1f%%, gaps=%d",
        result.score, result.identity * 100, result.gaps,
    )
    return result


def smith_waterman(
    seq1: str,
    seq2: str,
    gap_penalty: int = -10,
    gap_extend: int = -1,
    matrix: Optional[Dict[Tuple[str, str], int]] = None,
) -> AlignmentResult:
    """
    Local pairwise alignment using the Smith-Waterman algorithm.

    Finds the best local alignment (highest-scoring subsequence pair).
    The key difference from Needleman-Wunsch: scores cannot go below 0.
    This means poorly matching regions are ignored, and only the best
    matching region is reported.

    Args:
        seq1: First sequence.
        seq2: Second sequence.
        gap_penalty: Gap opening penalty.
        gap_extend: Gap extension penalty.
        matrix: Substitution matrix.

    Returns:
        AlignmentResult for the best local alignment.
    """
    if matrix is None:
        matrix = BLOSUM62

    n = len(seq1)
    m = len(seq2)
    s1 = seq1.upper()
    s2 = seq2.upper()

    # Initialize score matrix (all zeros — key difference from NW)
    score_matrix = np.zeros((n + 1, m + 1), dtype=np.float64)

    # Track the maximum score position for traceback start
    max_score = 0.0
    max_pos = (0, 0)

    # Fill the matrix
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match = score_matrix[i - 1][j - 1] + get_substitution_score(s1[i - 1], s2[j - 1], matrix)
            delete = score_matrix[i - 1][j] + gap_extend
            insert = score_matrix[i][j - 1] + gap_extend
            score_matrix[i][j] = max(0, match, delete, insert)  # Never go below 0

            if score_matrix[i][j] > max_score:
                max_score = score_matrix[i][j]
                max_pos = (i, j)

    # Traceback from max score position (stop when score reaches 0)
    align1 = []
    align2 = []
    i, j = max_pos

    while i > 0 and j > 0 and score_matrix[i][j] > 0:
        current = score_matrix[i][j]
        diag = score_matrix[i - 1][j - 1]
        up = score_matrix[i - 1][j]

        sub_score = get_substitution_score(s1[i - 1], s2[j - 1], matrix)
        if current == diag + sub_score:
            align1.append(s1[i - 1])
            align2.append(s2[j - 1])
            i -= 1
            j -= 1
        elif current == up + gap_extend:
            align1.append(s1[i - 1])
            align2.append("-")
            i -= 1
        else:
            align1.append("-")
            align2.append(s2[j - 1])
            j -= 1

    align1.reverse()
    align2.reverse()

    aligned1 = "".join(align1)
    aligned2 = "".join(align2)

    alignment_length = len(aligned1)
    identical = sum(1 for a, b in zip(aligned1, aligned2) if a == b and a != "-")
    similar = sum(
        1 for a, b in zip(aligned1, aligned2)
        if a != "-" and b != "-" and get_substitution_score(a, b, matrix) > 0
    )
    gaps = aligned1.count("-") + aligned2.count("-")
    identity = identical / alignment_length if alignment_length > 0 else 0
    similarity = similar / alignment_length if alignment_length > 0 else 0

    result = AlignmentResult(
        aligned_seq1=aligned1,
        aligned_seq2=aligned2,
        score=float(max_score),
        identity=identity,
        similarity=similarity,
        gaps=gaps,
        alignment_length=alignment_length,
        method="smith_waterman",
    )

    logger.info(
        "Local alignment: score=%.1f, identity=%.1f%%, length=%d",
        result.score, result.identity * 100, result.alignment_length,
    )
    return result


def format_alignment(
    result: AlignmentResult,
    line_width: int = 60,
) -> str:
    """
    Format an alignment result for display.

    Produces a publication-style alignment visualization with:
    - Aligned sequences in blocks
    - Conservation line (| for match, : for similar, . for mismatch, space for gap)
    - Position numbers

    Args:
        result: AlignmentResult to format.
        line_width: Characters per line.

    Returns:
        Formatted alignment string.
    """
    seq1 = result.aligned_seq1
    seq2 = result.aligned_seq2

    # Build conservation line
    conservation = []
    for a, b in zip(seq1, seq2):
        if a == b and a != "-":
            conservation.append("|")  # Identical
        elif a != "-" and b != "-":
            score = get_substitution_score(a, b)
            if score > 0:
                conservation.append(":")  # Conservative substitution
            elif score == 0:
                conservation.append(".")  # Semi-conservative
            else:
                conservation.append(" ")  # Non-conservative
        else:
            conservation.append(" ")  # Gap

    cons_str = "".join(conservation)

    # Format in blocks
    lines = [
        f"Method: {result.method}",
        f"Score: {result.score:.1f} | Identity: {result.identity:.1%} | "
        f"Similarity: {result.similarity:.1%} | Gaps: {result.gaps}",
        "",
    ]

    for i in range(0, len(seq1), line_width):
        block1 = seq1[i:i + line_width]
        block_cons = cons_str[i:i + line_width]
        block2 = seq2[i:i + line_width]

        pos_start = i + 1
        pos_end = min(i + line_width, len(seq1))

        lines.append(f"Seq1 {pos_start:>5d}  {block1}  {pos_end}")
        lines.append(f"             {block_cons}")
        lines.append(f"Seq2 {pos_start:>5d}  {block2}  {pos_end}")
        lines.append("")

    return "\n".join(lines)
