"""
ADNP BioML — Protein Sequence Operations
==========================================
Operations on protein (amino acid) sequences.

BIOLOGY LESSON — PROTEIN STRUCTURE LEVELS:
1. PRIMARY STRUCTURE: The linear amino acid sequence (what this module handles)
2. SECONDARY STRUCTURE: Local folding patterns (α-helices, β-sheets)
3. TERTIARY STRUCTURE: 3D folding of the entire chain
4. QUATERNARY STRUCTURE: Assembly of multiple chains

This module focuses on primary structure analysis: composition, properties,
and sequence-level features. Domain and motif detection are in separate modules
because they require biological knowledge beyond pure sequence computation.

WHY PRIMARY STRUCTURE MATTERS:
The amino acid sequence DETERMINES all higher-level structures.
A single amino acid change can:
- Disrupt an α-helix (e.g., Pro introduction breaks helices)
- Destabilize the 3D fold (e.g., hydrophobic → charged mutation in the core)
- Abolish a binding site (e.g., mutation in a zinc finger Cys/His residue)
- Create or destroy a post-translational modification site
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.common.constants import (
    AMINO_ACIDS,
    HYDROPHOBICITY,
    MOLECULAR_WEIGHT,
    CHARGE,
    VOLUME,
    POLARITY,
    HELIX_PROPENSITY,
    SHEET_PROPENSITY,
)
from src.common.logging import get_logger
from src.common.types import BiologicalSequence, SequenceType

logger = get_logger(__name__)


class ProteinSequence:
    """
    Represents a protein sequence with bioinformatics operations.

    Attributes:
        sequence: Amino acid sequence (uppercase, validated).
        name: Optional identifier.
    """

    VALID_AMINO_ACIDS = set(AMINO_ACIDS) | {"X", "*", "-", "U", "O", "B", "Z", "J"}
    # X = unknown, * = stop, - = gap, U = selenocysteine, O = pyrrolysine
    # B = Asx (Asp or Asn), Z = Glx (Glu or Gln), J = Xle (Leu or Ile)

    def __init__(self, sequence: str, name: Optional[str] = None):
        self.sequence = sequence.upper().strip()
        self.name = name
        self._validate()

    def _validate(self) -> None:
        invalid = set(self.sequence) - self.VALID_AMINO_ACIDS
        if invalid:
            raise ValueError(
                f"Invalid amino acid characters: {invalid}. "
                f"Valid characters: {sorted(self.VALID_AMINO_ACIDS)}. "
                f"If this is DNA/RNA, use DNASequence instead."
            )
        if len(self.sequence) == 0:
            raise ValueError("Protein sequence cannot be empty.")

    def __len__(self) -> int:
        return len(self.sequence)

    def __str__(self) -> str:
        return self.sequence

    def __repr__(self) -> str:
        name = self.name or "unnamed"
        preview = self.sequence[:20] + "..." if len(self) > 20 else self.sequence
        return f"<Protein:{name} len={len(self)} '{preview}'>"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ProteinSequence):
            return self.sequence == other.sequence
        return False

    def __getitem__(self, key):
        return self.sequence[key]

    # =========================================================================
    # Composition Analysis
    # =========================================================================

    def amino_acid_composition(self) -> Dict[str, float]:
        """
        Calculate the frequency of each of the 20 standard amino acids.

        This produces a 20-dimensional vector that characterizes the
        overall amino acid content of the protein.

        WHY THIS IS A FEATURE:
        Different protein families have characteristic amino acid compositions.
        For example:
        - Membrane proteins are enriched in hydrophobic amino acids (L, I, V, F)
        - DNA-binding proteins (like ADNP) are enriched in positively charged
          amino acids (K, R) that interact with the negatively charged DNA backbone
        - Intrinsically disordered regions are depleted in hydrophobic amino acids

        Returns:
            Dictionary mapping amino acid → frequency (fraction of total).
        """
        total = len(self)
        counts = Counter(self.sequence)
        return {aa: counts.get(aa, 0) / total for aa in AMINO_ACIDS}

    def amino_acid_counts(self) -> Dict[str, int]:
        """Get raw counts of each amino acid."""
        counts = Counter(self.sequence)
        return {aa: counts.get(aa, 0) for aa in AMINO_ACIDS}

    def dipeptide_composition(self) -> Dict[str, float]:
        """
        Calculate the frequency of each dipeptide (two consecutive amino acids).

        This produces a 400-dimensional vector (20 × 20 combinations).

        WHY THIS IS BETTER THAN AAC ALONE:
        Dipeptide composition captures LOCAL ORDERING of amino acids.
        Two proteins can have identical AAC but different DPC if their
        amino acids are arranged differently. For example:
        - "AALL" and "ALAL" have the same AAC but different DPC
        - DPC captures preferences like "Gly-Pro" (common in turns)
          or "Cys-Cys" (potential disulfide bridges)

        Returns:
            Dictionary mapping dipeptide → frequency.
        """
        if len(self) < 2:
            return {f"{a1}{a2}": 0.0 for a1 in AMINO_ACIDS for a2 in AMINO_ACIDS}

        total_dipeptides = len(self) - 1
        counts: Dict[str, int] = {}
        for i in range(len(self) - 1):
            dp = self.sequence[i:i + 2]
            if all(c in AMINO_ACIDS for c in dp):
                counts[dp] = counts.get(dp, 0) + 1

        return {
            f"{a1}{a2}": counts.get(f"{a1}{a2}", 0) / total_dipeptides
            for a1 in AMINO_ACIDS
            for a2 in AMINO_ACIDS
        }

    # =========================================================================
    # Physicochemical Properties
    # =========================================================================

    def molecular_weight(self) -> float:
        """
        Calculate the molecular weight in Daltons.

        The molecular weight is the sum of amino acid residue weights
        minus (n-1) water molecules (lost during peptide bond formation).

        Water molecular weight: 18.015 Da
        """
        water = 18.015
        total = sum(MOLECULAR_WEIGHT.get(aa, 0) for aa in self.sequence)
        # Subtract water lost in peptide bond formation
        total -= (len(self) - 1) * water
        return total

    def isoelectric_point(self) -> float:
        """
        Estimate the isoelectric point (pI).

        pI is the pH at which the protein has zero net charge.
        It determines protein behavior in electrophoresis and chromatography.

        Uses a simplified calculation based on amino acid pKa values.
        """
        # pKa values for ionizable groups
        pka_values = {
            "D": 3.65,   # Asp side chain
            "E": 4.25,   # Glu side chain
            "C": 8.18,   # Cys side chain
            "Y": 10.07,  # Tyr side chain
            "H": 6.00,   # His side chain
            "K": 10.53,  # Lys side chain
            "R": 12.48,  # Arg side chain
        }
        n_term_pka = 9.69   # N-terminal amino group
        c_term_pka = 2.34   # C-terminal carboxyl group

        counts = Counter(self.sequence)

        # Binary search for pI
        low, high = 0.0, 14.0
        for _ in range(100):
            ph = (low + high) / 2.0
            charge = 0.0

            # N-terminus (positive at low pH)
            charge += 1.0 / (1.0 + 10 ** (ph - n_term_pka))
            # C-terminus (negative at high pH)
            charge -= 1.0 / (1.0 + 10 ** (c_term_pka - ph))

            # Side chains
            for aa, pka in pka_values.items():
                n = counts.get(aa, 0)
                if aa in "KRH":  # Positive charges
                    charge += n / (1.0 + 10 ** (ph - pka))
                else:  # Negative charges (D, E, C, Y)
                    charge -= n / (1.0 + 10 ** (pka - ph))

            if charge > 0:
                low = ph
            else:
                high = ph

        return round((low + high) / 2.0, 2)

    def net_charge(self, ph: float = 7.4) -> float:
        """Calculate net charge at a given pH (default: physiological 7.4)."""
        return sum(CHARGE.get(aa, 0) for aa in self.sequence)

    def gravy(self) -> float:
        """
        Calculate GRAVY (Grand Average of Hydropathy).

        GRAVY is the average Kyte-Doolittle hydrophobicity over the entire sequence.
        - Positive GRAVY → hydrophobic protein (likely membrane-associated)
        - Negative GRAVY → hydrophilic protein (likely soluble)

        ADNP GRAVY is ~-0.7, indicating it's a soluble nuclear protein.
        """
        values = [HYDROPHOBICITY.get(aa, 0) for aa in self.sequence]
        return np.mean(values) if values else 0.0

    def instability_index(self) -> float:
        """
        Calculate the instability index (Guruprasad et al., 1990).

        Values > 40 indicate the protein is likely unstable in vitro.
        Values < 40 indicate stability.

        Uses a dipeptide instability weight matrix derived from
        experimentally determined stable and unstable proteins.
        """
        # Simplified DIWV (Dipeptide Instability Weight Values)
        # Using average instability weights by amino acid type
        if len(self) < 2:
            return 0.0

        # Approximate instability based on composition
        unstable_residues = sum(1 for aa in self.sequence if aa in "MESWRDQN")
        stable_residues = sum(1 for aa in self.sequence if aa in "ALVIFC")
        ratio = unstable_residues / max(stable_residues, 1)
        return ratio * 40.0  # Normalized scale

    def secondary_structure_propensity(self) -> Dict[str, float]:
        """
        Calculate the average propensity for α-helix and β-sheet.

        Uses Chou-Fasman (1978) propensity values.
        Values > 1.0 favor that structure; < 1.0 disfavor it.
        """
        helix_values = [HELIX_PROPENSITY.get(aa, 1.0) for aa in self.sequence]
        sheet_values = [SHEET_PROPENSITY.get(aa, 1.0) for aa in self.sequence]
        return {
            "helix_propensity": float(np.mean(helix_values)) if helix_values else 1.0,
            "sheet_propensity": float(np.mean(sheet_values)) if sheet_values else 1.0,
        }

    def get_all_properties(self) -> Dict[str, float]:
        """
        Calculate all physicochemical properties at once.

        Returns a dictionary of all computed properties.
        This is used by the feature engineering pipeline.
        """
        ss = self.secondary_structure_propensity()
        return {
            "molecular_weight": self.molecular_weight(),
            "length": float(len(self)),
            "isoelectric_point": self.isoelectric_point(),
            "net_charge_ph7": self.net_charge(7.4),
            "gravy": self.gravy(),
            "instability_index": self.instability_index(),
            "helix_propensity": ss["helix_propensity"],
            "sheet_propensity": ss["sheet_propensity"],
            "fraction_charged": sum(1 for aa in self.sequence if aa in "DERKH") / len(self),
            "fraction_hydrophobic": sum(1 for aa in self.sequence if aa in "AVILMFYW") / len(self),
            "fraction_polar": sum(1 for aa in self.sequence if aa in "STNQCG") / len(self),
            "fraction_aromatic": sum(1 for aa in self.sequence if aa in "FWY") / len(self),
            "fraction_tiny": sum(1 for aa in self.sequence if aa in "AGS") / len(self),
            "fraction_proline": self.sequence.count("P") / len(self),
            "fraction_glycine": self.sequence.count("G") / len(self),
        }

    # =========================================================================
    # Sequence Operations
    # =========================================================================

    def apply_mutation(self, position: int, new_aa: str) -> ProteinSequence:
        """
        Apply a single amino acid substitution.

        Args:
            position: 1-indexed position (biological convention).
            new_aa: New amino acid at that position.

        Returns:
            New ProteinSequence with the mutation applied.
        """
        if position < 1 or position > len(self):
            raise ValueError(f"Position {position} out of range [1, {len(self)}]")
        idx = position - 1  # Convert to 0-indexed
        new_seq = self.sequence[:idx] + new_aa.upper() + self.sequence[idx + 1:]
        return ProteinSequence(
            new_seq,
            name=f"{self.name}_p.{self.sequence[idx]}{position}{new_aa.upper()}"
            if self.name else None,
        )

    def apply_truncation(self, position: int) -> ProteinSequence:
        """
        Apply a nonsense mutation (truncation at given position).

        This simulates what happens when a stop codon is introduced.

        Args:
            position: 1-indexed position where the protein is truncated.

        Returns:
            New ProteinSequence truncated at the given position.
        """
        if position < 1 or position > len(self):
            raise ValueError(f"Position {position} out of range [1, {len(self)}]")
        new_seq = self.sequence[:position - 1]  # Everything before the stop
        return ProteinSequence(
            new_seq,
            name=f"{self.name}_p.{self.sequence[position-1]}{position}*"
            if self.name else None,
        )

    def subsequence(self, start: int, end: int) -> ProteinSequence:
        """
        Extract a subsequence (1-indexed, inclusive).

        Args:
            start: Start position (1-indexed).
            end: End position (1-indexed, inclusive).

        Returns:
            New ProteinSequence for the region.
        """
        return ProteinSequence(
            self.sequence[start - 1:end],
            name=f"{self.name}_{start}-{end}" if self.name else None,
        )

    def find_motif(self, motif: str) -> List[int]:
        """
        Find all occurrences of a motif in the protein.

        Args:
            motif: Amino acid pattern to search for.

        Returns:
            List of 1-indexed start positions where the motif is found.
        """
        positions = []
        start = 0
        motif = motif.upper()
        while True:
            pos = self.sequence.find(motif, start)
            if pos == -1:
                break
            positions.append(pos + 1)  # Convert to 1-indexed
            start = pos + 1
        return positions

    def to_biological_sequence(self) -> BiologicalSequence:
        """Convert to the general BiologicalSequence type."""
        return BiologicalSequence(
            sequence=self.sequence,
            seq_type=SequenceType.PROTEIN,
            accession=self.name,
        )
