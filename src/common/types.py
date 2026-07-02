"""
ADNP BioML Platform — Type Definitions
========================================
Custom types used across the entire codebase.

WHY CUSTOM TYPES?
Without custom types, function signatures look like this:
    def predict(sequences: List[str], model: Any) -> List[float]

With custom types, they look like this:
    def predict(sequences: List[ProteinSequence], model: TrainedModel) -> List[PathogenicityScore]

The second version is self-documenting. A reviewer instantly understands
what goes in and what comes out. More importantly, static type checkers
(mypy, pyright) can catch errors BEFORE runtime.

BIOLOGICAL CONTEXT:
In bioinformatics, strings are dangerous. A DNA sequence, RNA sequence,
protein sequence, and a FASTA header are all str — but passing a DNA
sequence to a function expecting protein will silently produce garbage.
These types prevent that.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


# =============================================================================
# Sequence Types
# =============================================================================

class SequenceType(Enum):
    """Biological sequence type."""
    DNA = "dna"
    RNA = "rna"
    PROTEIN = "protein"
    UNKNOWN = "unknown"


class MutationType(Enum):
    """Types of genetic mutations."""
    MISSENSE = "missense"           # One amino acid → different amino acid
    NONSENSE = "nonsense"           # Amino acid → stop codon (Ter/*)
    SILENT = "silent"               # Codon changes but amino acid stays same
    FRAMESHIFT = "frameshift"       # Insertion/deletion that shifts reading frame
    INSERTION = "insertion"         # Extra nucleotides/amino acids added
    DELETION = "deletion"           # Nucleotides/amino acids removed
    SPLICE_SITE = "splice_site"     # Disrupts intron/exon boundary
    UNKNOWN = "unknown"


class ClinicalSignificance(Enum):
    """ClinVar clinical significance classifications."""
    PATHOGENIC = "Pathogenic"
    LIKELY_PATHOGENIC = "Likely pathogenic"
    UNCERTAIN = "Uncertain significance"
    LIKELY_BENIGN = "Likely benign"
    BENIGN = "Benign"
    CONFLICTING = "Conflicting interpretations"
    NOT_PROVIDED = "not provided"


@dataclass
class BiologicalSequence:
    """
    A biological sequence with metadata.

    This is the fundamental data unit in the pipeline. Every sequence
    carries its identity (accession), type (DNA/RNA/Protein), and
    optional metadata (organism, gene, description).

    WHY A DATACLASS?
    We need more than just a string. A FASTA record has a header
    (containing accession, gene name, organism) and a sequence.
    Losing the header means losing the ability to trace results
    back to their source — unacceptable in research.
    """
    sequence: str
    seq_type: SequenceType
    accession: Optional[str] = None
    description: Optional[str] = None
    gene_name: Optional[str] = None
    organism: Optional[str] = None

    def __len__(self) -> int:
        return len(self.sequence)

    def __str__(self) -> str:
        return self.sequence

    def __repr__(self) -> str:
        acc = self.accession or "unknown"
        return f"<{self.seq_type.value}:{acc} len={len(self)}>"

    @property
    def is_valid(self) -> bool:
        """Check if sequence contains only valid characters for its type."""
        from src.common.constants import DNA_BASES, RNA_BASES, AMINO_ACIDS
        valid_chars = {
            SequenceType.DNA: set(DNA_BASES) | {"N"},
            SequenceType.RNA: set(RNA_BASES) | {"N"},
            SequenceType.PROTEIN: set(AMINO_ACIDS) | {"X", "*", "-"},
        }
        if self.seq_type == SequenceType.UNKNOWN:
            return True
        return all(c in valid_chars.get(self.seq_type, set()) for c in self.sequence.upper())


@dataclass
class Variant:
    """
    A genetic or protein variant (mutation).

    Represents a specific change at a specific position.
    Uses HGVS nomenclature conventions.

    BIOLOGICAL CONTEXT:
    In ADNP research, variants are the central object.
    Each variant has a position, a reference residue, and an
    alternate residue. For example, p.Tyr719* means:
    - Position 719
    - Reference: Tyrosine (Y)
    - Alternate: Stop codon (*)
    - This is a NONSENSE mutation that truncates the protein

    WHY TRACK ALL THESE FIELDS?
    ClinVar, dbSNP, and UniProt each report variants differently.
    We normalize everything into this structure so downstream
    analysis is consistent regardless of data source.
    """
    position: int                    # 1-indexed amino acid position
    reference: str                   # Reference amino acid (single-letter)
    alternate: str                   # Alternate amino acid (single-letter, * for stop)
    mutation_type: MutationType = MutationType.UNKNOWN
    clinical_significance: ClinicalSignificance = ClinicalSignificance.NOT_PROVIDED
    hgvs_protein: Optional[str] = None   # e.g., "p.Tyr719*"
    hgvs_coding: Optional[str] = None    # e.g., "c.2157C>A"
    dbsnp_id: Optional[str] = None       # e.g., "rs123456789"
    clinvar_id: Optional[str] = None     # ClinVar variation ID
    source: Optional[str] = None         # Where this variant came from

    @property
    def is_pathogenic(self) -> bool:
        """Binary pathogenicity label for ML classification."""
        return self.clinical_significance in (
            ClinicalSignificance.PATHOGENIC,
            ClinicalSignificance.LIKELY_PATHOGENIC,
        )

    @property
    def is_benign(self) -> bool:
        """Binary benign label for ML classification."""
        return self.clinical_significance in (
            ClinicalSignificance.BENIGN,
            ClinicalSignificance.LIKELY_BENIGN,
        )

    @property
    def label(self) -> Optional[int]:
        """Binary label for ML: 1=pathogenic, 0=benign, None=uncertain."""
        if self.is_pathogenic:
            return 1
        elif self.is_benign:
            return 0
        return None

    def __repr__(self) -> str:
        return f"<Variant {self.hgvs_protein or f'{self.reference}{self.position}{self.alternate}'} [{self.clinical_significance.value}]>"


@dataclass
class MutantSequence:
    """
    A protein sequence with an applied variant.

    Links the full mutant sequence to its source variant and wild-type.
    This is what gets fed into the ML models.
    """
    sequence: str                   # Full mutant protein sequence
    variant: Variant                # The variant that was applied
    wildtype_sequence: str          # Original unmutated sequence
    accession: Optional[str] = None

    @property
    def label(self) -> Optional[int]:
        """Binary label from the variant."""
        return self.variant.label

    def __repr__(self) -> str:
        return f"<MutantSeq {self.variant} len={len(self.sequence)}>"


@dataclass
class ProteinDomain:
    """
    A functional domain within a protein.

    BIOLOGICAL CONTEXT:
    Proteins are not uniform sequences — they contain discrete functional
    units called domains. Each domain has a specific 3D structure and
    function. Mutations within domains are much more likely to be
    pathogenic than mutations in unstructured regions.
    """
    name: str
    start: int          # 1-indexed
    end: int            # 1-indexed, inclusive
    domain_type: str    # "zinc_finger", "homeobox", "nls", etc.
    description: Optional[str] = None

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def contains_position(self, pos: int) -> bool:
        """Check if a position falls within this domain."""
        return self.start <= pos <= self.end


@dataclass
class AlignmentResult:
    """Result of a pairwise sequence alignment."""
    aligned_seq1: str
    aligned_seq2: str
    score: float
    identity: float         # Fraction of identical positions
    similarity: float       # Fraction of similar positions (for proteins)
    gaps: int               # Total gap positions
    alignment_length: int
    method: str             # "needleman_wunsch" or "smith_waterman"

    def __repr__(self) -> str:
        return (
            f"<Alignment method={self.method} score={self.score:.1f} "
            f"identity={self.identity:.1%} gaps={self.gaps}>"
        )


@dataclass
class FeatureVector:
    """
    A feature vector for one sequence, ready for ML input.

    Tracks which features came from which source so we can
    map SHAP values back to biological meaning.
    """
    values: np.ndarray                      # The actual feature values
    feature_names: List[str]                # Name of each feature
    feature_sources: Dict[str, List[int]]   # Source → list of indices
    sequence_id: Optional[str] = None       # Accession or identifier

    @property
    def dimension(self) -> int:
        return len(self.values)


@dataclass
class PredictionResult:
    """
    Output of a model prediction for one sequence.

    Includes not just the predicted label but also the probability,
    feature importance, and biological interpretation.
    """
    sequence_id: str
    predicted_label: int             # 0=benign, 1=pathogenic
    probability: float               # P(pathogenic)
    model_name: str
    top_features: Optional[List[Tuple[str, float]]] = None   # Feature name → SHAP value
    biological_interpretation: Optional[str] = None


@dataclass
class EvaluationReport:
    """
    Comprehensive evaluation results for one model.
    """
    model_name: str
    metrics: Dict[str, float]
    confusion_matrix: Optional[np.ndarray] = None
    cv_scores: Optional[Dict[str, List[float]]] = None
    calibration_data: Optional[Dict[str, np.ndarray]] = None
