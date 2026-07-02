"""
ADNP BioML — DNA Sequence Operations
=======================================
Core operations on DNA sequences.

BIOLOGY LESSON — DNA STRUCTURE:
DNA is a double-stranded molecule. The two strands run in opposite
directions (antiparallel): one 5'→3', the other 3'→5'.

The bases pair by complementarity:
    A ↔ T  (Adenine  ↔ Thymine)   — 2 hydrogen bonds
    C ↔ G  (Cytosine ↔ Guanine)   — 3 hydrogen bonds

The SENSE (coding) strand has the same sequence as the mRNA (with T instead of U).
The TEMPLATE (antisense) strand is what RNA polymerase actually reads.

For gene expression:
    Template strand (3'→5') → [RNA polymerase reads this] → mRNA (5'→3')
    The mRNA matches the sense strand (with U instead of T).

WHY THIS MODULE EXISTS:
Before we can do transcription, we need to work with DNA sequences:
validate them, compute properties (GC content, ORFs), find restriction
sites, and generate the complement/reverse complement.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

from src.common.constants import DNA_BASES, DNA_COMPLEMENT
from src.common.logging import get_logger
from src.common.types import BiologicalSequence, SequenceType

logger = get_logger(__name__)


class DNASequence:
    """
    Represents a DNA sequence with bioinformatics operations.

    DESIGN DECISION: Class vs functions
    We use a class because DNA operations are stateful — you compute
    properties of a specific sequence, and you want to chain operations
    (e.g., find ORFs, then translate each one). A class keeps the
    sequence and its properties together.

    Attributes:
        sequence: The raw DNA sequence string (uppercase, validated).
        name: Optional identifier for the sequence.
    """

    def __init__(self, sequence: str, name: Optional[str] = None):
        """
        Initialize a DNA sequence.

        Args:
            sequence: DNA string containing only A, T, C, G (and optionally N).
            name: Optional name/accession for the sequence.

        Raises:
            ValueError: If sequence contains invalid characters.
        """
        self.sequence = sequence.upper().strip()
        self.name = name
        self._validate()

    def _validate(self) -> None:
        """Validate that the sequence contains only valid DNA characters."""
        invalid = set(self.sequence) - DNA_BASES - {"N"}
        if invalid:
            raise ValueError(
                f"Invalid DNA characters: {invalid}. "
                f"DNA must contain only A, T, C, G (and N for ambiguous). "
                f"If this is RNA, use 'U' → 'T' conversion first. "
                f"If this is protein, use the ProteinSequence class."
            )
        if len(self.sequence) == 0:
            raise ValueError("DNA sequence cannot be empty.")

    def __len__(self) -> int:
        return len(self.sequence)

    def __str__(self) -> str:
        return self.sequence

    def __repr__(self) -> str:
        name = self.name or "unnamed"
        preview = self.sequence[:30] + "..." if len(self) > 30 else self.sequence
        return f"<DNA:{name} len={len(self)} '{preview}'>"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, DNASequence):
            return self.sequence == other.sequence
        return False

    def __getitem__(self, key):
        """Allow slicing: dna[10:20] returns a new DNASequence."""
        result = self.sequence[key]
        return DNASequence(result, name=f"{self.name}_slice" if self.name else None)

    # =========================================================================
    # Core Operations
    # =========================================================================

    def complement(self) -> DNASequence:
        """
        Get the complementary strand.

        The complement replaces each base with its pair:
        A→T, T→A, C→G, G→C

        This gives you the OTHER strand of the double helix.

        Returns:
            New DNASequence with the complementary sequence.
        """
        comp = "".join(DNA_COMPLEMENT.get(base, "N") for base in self.sequence)
        return DNASequence(comp, name=f"{self.name}_complement" if self.name else None)

    def reverse_complement(self) -> DNASequence:
        """
        Get the reverse complement.

        WHY REVERSE COMPLEMENT?
        DNA strands run antiparallel. If the sense strand reads 5'-ATCG-3',
        the antisense strand reads 3'-TAGC-5', which in standard 5'→3'
        notation is 5'-CGAT-3'. The reverse complement gives you the
        other strand in the conventional reading direction.

        This is one of the most important operations in bioinformatics.
        Every time you search for a motif on "both strands," you're
        searching the sequence AND its reverse complement.

        Returns:
            New DNASequence with the reverse complementary sequence.
        """
        comp = self.complement()
        rev_comp = comp.sequence[::-1]
        return DNASequence(
            rev_comp,
            name=f"{self.name}_revcomp" if self.name else None,
        )

    # =========================================================================
    # Sequence Properties
    # =========================================================================

    def gc_content(self) -> float:
        """
        Calculate GC content as a fraction (0.0 to 1.0).

        WHY GC CONTENT MATTERS:
        1. G-C base pairs have 3 hydrogen bonds (vs 2 for A-T), making
           GC-rich regions more thermally stable (higher melting temperature).
        2. GC content affects gene expression levels.
        3. Coding regions typically have higher GC content than non-coding.
        4. The human genome averages ~41% GC content, but varies by region.
        5. ADNP gene GC content is ~53%, which is above average.

        Returns:
            Fraction of G+C bases in the sequence.
        """
        if len(self) == 0:
            return 0.0
        gc_count = self.sequence.count("G") + self.sequence.count("C")
        return gc_count / len(self)

    def nucleotide_composition(self) -> Dict[str, int]:
        """Count occurrences of each nucleotide."""
        return dict(Counter(self.sequence))

    def nucleotide_frequencies(self) -> Dict[str, float]:
        """Get frequency (fraction) of each nucleotide."""
        counts = self.nucleotide_composition()
        total = sum(counts.values())
        return {base: count / total for base, count in counts.items()} if total > 0 else {}

    # =========================================================================
    # K-mer Analysis
    # =========================================================================

    def extract_kmers(self, k: int) -> List[str]:
        """
        Extract all k-mers (subsequences of length k).

        K-mers are the foundation of many bioinformatics algorithms:
        - Genome assembly (de Bruijn graphs)
        - Sequence comparison
        - Motif discovery

        Your notebook had this as a standalone function.
        Now it's a method on the sequence object.

        Args:
            k: Length of each k-mer.

        Returns:
            List of all k-mers in order of appearance.
        """
        if k < 1:
            raise ValueError(f"k must be ≥ 1, got {k}")
        if k > len(self):
            raise ValueError(f"k ({k}) > sequence length ({len(self)})")
        return [self.sequence[i:i + k] for i in range(len(self) - k + 1)]

    def kmer_frequencies(self, k: int) -> Dict[str, int]:
        """
        Count frequency of each unique k-mer.

        Args:
            k: Length of k-mers.

        Returns:
            Dictionary mapping k-mer strings to their counts.
        """
        return dict(Counter(self.extract_kmers(k)))

    # =========================================================================
    # Open Reading Frame (ORF) Detection
    # =========================================================================

    def find_orfs(self, min_length: int = 100) -> List[Tuple[int, int, str]]:
        """
        Find all Open Reading Frames (ORFs) in all 6 reading frames.

        An ORF is a sequence that starts with ATG (start codon) and ends
        with a stop codon (TAA, TAG, TGA), with no internal stop codons.

        WHY 6 READING FRAMES?
        DNA is double-stranded and can be read in 3 positions on each strand:
        - Sense strand: frame +1 (start at pos 0), +2 (pos 1), +3 (pos 2)
        - Antisense strand: frame -1, -2, -3

        A real gene could be on either strand in any frame.

        Args:
            min_length: Minimum ORF length in nucleotides (default 100 = ~33 aa).

        Returns:
            List of (start_position, end_position, frame) tuples.
        """
        orfs = []
        stop_codons_dna = {"TAA", "TAG", "TGA"}

        # Check all 3 forward reading frames
        for frame in range(3):
            i = frame
            while i < len(self) - 2:
                codon = self.sequence[i:i + 3]
                if codon == "ATG":
                    # Found a start codon — scan for stop codon
                    orf_start = i
                    j = i + 3
                    while j < len(self) - 2:
                        next_codon = self.sequence[j:j + 3]
                        if next_codon in stop_codons_dna:
                            orf_end = j + 3  # Include the stop codon
                            if orf_end - orf_start >= min_length:
                                orfs.append((orf_start, orf_end, f"+{frame + 1}"))
                            break
                        j += 3
                    i = j + 3  # Skip past the stop codon
                else:
                    i += 3

        # Check all 3 reverse complement reading frames
        rc = self.reverse_complement()
        for frame in range(3):
            i = frame
            while i < len(rc) - 2:
                codon = rc.sequence[i:i + 3]
                if codon == "ATG":
                    orf_start = i
                    j = i + 3
                    while j < len(rc) - 2:
                        next_codon = rc.sequence[j:j + 3]
                        if next_codon in stop_codons_dna:
                            orf_end = j + 3
                            if orf_end - orf_start >= min_length:
                                orfs.append((orf_start, orf_end, f"-{frame + 1}"))
                            break
                        j += 3
                    i = j + 3
                else:
                    i += 3

        logger.info("Found %d ORFs (min length %d nt) in %s", len(orfs), min_length, self.name)
        return orfs

    # =========================================================================
    # Restriction Enzyme Sites
    # =========================================================================

    def find_restriction_sites(self) -> Dict[str, List[int]]:
        """
        Find common restriction enzyme recognition sites.

        Restriction enzymes cut DNA at specific sequences. These are
        used in molecular cloning and diagnostics.

        Returns:
            Dictionary mapping enzyme name → list of cut positions.
        """
        # Common restriction enzymes and their recognition sequences
        enzymes: Dict[str, str] = {
            "EcoRI": "GAATTC",
            "BamHI": "GGATCC",
            "HindIII": "AAGCTT",
            "NotI": "GCGGCCGC",
            "XhoI": "CTCGAG",
            "NdeI": "CATATG",
            "SalI": "GTCGAC",
            "PstI": "CTGCAG",
            "SmaI": "CCCGGG",
            "KpnI": "GGTACC",
        }

        results: Dict[str, List[int]] = {}
        for enzyme, site in enzymes.items():
            positions = []
            start = 0
            while True:
                pos = self.sequence.find(site, start)
                if pos == -1:
                    break
                positions.append(pos)
                start = pos + 1
            if positions:
                results[enzyme] = positions

        return results

    # =========================================================================
    # Conversion
    # =========================================================================

    def to_biological_sequence(self) -> BiologicalSequence:
        """Convert to the general BiologicalSequence type."""
        return BiologicalSequence(
            sequence=self.sequence,
            seq_type=SequenceType.DNA,
            accession=self.name,
        )

    def to_rna(self) -> str:
        """
        Convert DNA to RNA by replacing T with U.

        NOTE: This is a simplified view. Real transcription involves
        RNA polymerase reading the TEMPLATE strand and producing mRNA
        that matches the SENSE strand. See transcription.py for the
        full implementation.

        Returns:
            RNA sequence string.
        """
        return self.sequence.replace("T", "U")
