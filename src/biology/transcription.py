"""
ADNP BioML — DNA Transcription
================================
DNA → pre-mRNA → mature mRNA

BIOLOGY LESSON — TRANSCRIPTION:
Transcription is the first step of gene expression. RNA polymerase II
binds to the PROMOTER region (upstream of the gene), unwinds the DNA
double helix, and reads the TEMPLATE STRAND in the 3'→5' direction,
synthesizing a complementary mRNA strand in the 5'→3' direction.

The resulting mRNA has the SAME sequence as the sense/coding strand
of the DNA, except with Uracil (U) replacing Thymine (T).

STEPS IN EUKARYOTIC TRANSCRIPTION:
1. INITIATION: RNA Pol II binds promoter (TATA box at ~-25 position)
2. ELONGATION: Nucleotides added to growing mRNA chain
3. TERMINATION: Polyadenylation signal (AAUAAA) triggers release
4. POST-TRANSCRIPTIONAL MODIFICATIONS:
   - 5' cap: 7-methylguanosine cap added for ribosome recognition
   - 3' poly-A tail: ~200 adenines added for mRNA stability
   - Splicing: Introns removed (see splicing.py)

WHY THIS MATTERS FOR ADNP:
- ADNP gene promoter contains CpG islands (GC-rich regions)
- Mutations in the promoter can reduce ADNP expression without
  changing the protein sequence → epigenetic regulation
- The ADNP mRNA is ~4.5 kb, but the protein-coding region is ~3.3 kb
  (the rest is 5'UTR and 3'UTR)
"""

from __future__ import annotations

from typing import Optional, Tuple

from src.biology.dna import DNASequence
from src.common.logging import get_logger

logger = get_logger(__name__)


# =============================================================================
# PROMOTER ELEMENTS
# =============================================================================
# These are DNA sequences that RNA polymerase recognizes to start transcription.

TATA_BOX: str = "TATAAA"       # Goldberg-Hogness box, typically at -25 to -30
GC_BOX: str = "GGGCGG"         # Sp1 binding site, in GC-rich promoters
CAAT_BOX: str = "CCAAT"        # Enhancer element, typically at -70 to -80

# Polyadenylation signal (on mRNA, marks where poly-A tail is added)
POLYA_SIGNAL_DNA: str = "AATAAA"  # DNA version (AAUAAA on mRNA)


def transcribe(
    dna: DNASequence,
    strand: str = "sense",
) -> str:
    """
    Transcribe a DNA sequence to pre-mRNA.

    WHAT HAPPENS:
    1. If input is the SENSE (coding) strand: simply replace T → U
       (because the mRNA has the same sequence as the sense strand)
    2. If input is the TEMPLATE (antisense) strand: take the complement
       first, then replace T → U

    IMPORTANT DISTINCTION:
    - Sense strand = coding strand = non-template strand
      → Has the same sequence as the mRNA (except T vs U)
    - Template strand = antisense strand
      → RNA polymerase reads this one to make mRNA

    Most DNA sequences in databases (NCBI, GenBank) are given as the
    SENSE strand. So the default behavior is T → U substitution.

    Args:
        dna: Input DNA sequence.
        strand: "sense" (default) or "template". Specifies which
                strand the input represents.

    Returns:
        pre-mRNA sequence as a string.

    Example:
        >>> dna = DNASequence("ATGCGATCG")
        >>> transcribe(dna, strand="sense")
        'AUGCGAUCG'
    """
    if strand == "sense":
        # The sense strand matches the mRNA, just swap T → U
        mrna = dna.sequence.replace("T", "U")
    elif strand == "template":
        # The template strand is complementary to the mRNA
        # First get complement (= sense strand), then T → U
        sense = dna.complement()
        mrna = sense.sequence.replace("T", "U")
    else:
        raise ValueError(f"strand must be 'sense' or 'template', got '{strand}'")

    logger.info(
        "Transcribed %d nt DNA → %d nt pre-mRNA (strand: %s)",
        len(dna), len(mrna), strand,
    )
    return mrna


def find_promoter_elements(dna: DNASequence) -> dict:
    """
    Scan a DNA sequence for common promoter elements.

    These elements control WHERE and WHEN transcription starts.
    Finding them helps identify the transcription start site (TSS).

    BIOLOGICAL CONTEXT:
    - TATA box: ~25-30 bp upstream of TSS. Found in ~24% of human promoters.
    - GC box: In GC-rich promoters (like ADNP). Bound by Sp1 transcription factor.
    - CAAT box: ~70-80 bp upstream of TSS. Enhancer element.

    Args:
        dna: DNA sequence to scan.

    Returns:
        Dictionary with found elements and their positions.
    """
    results = {
        "tata_boxes": [],
        "gc_boxes": [],
        "caat_boxes": [],
        "polya_signals": [],
    }

    seq = dna.sequence

    # Find TATA boxes
    start = 0
    while True:
        pos = seq.find(TATA_BOX, start)
        if pos == -1:
            break
        results["tata_boxes"].append(pos)
        start = pos + 1

    # Find GC boxes
    start = 0
    while True:
        pos = seq.find(GC_BOX, start)
        if pos == -1:
            break
        results["gc_boxes"].append(pos)
        start = pos + 1

    # Find CAAT boxes (check both orientations)
    for motif in [CAAT_BOX, CAAT_BOX[::-1]]:
        start = 0
        while True:
            pos = seq.find(motif, start)
            if pos == -1:
                break
            results["caat_boxes"].append(pos)
            start = pos + 1

    # Find polyadenylation signals
    start = 0
    while True:
        pos = seq.find(POLYA_SIGNAL_DNA, start)
        if pos == -1:
            break
        results["polya_signals"].append(pos)
        start = pos + 1

    total = sum(len(v) for v in results.values())
    logger.info("Found %d promoter elements in %s", total, dna.name)
    return results


def add_five_prime_cap(mrna: str) -> str:
    """
    Simulate 5' capping of mRNA.

    In real biology, a 7-methylguanosine (m7G) cap is added to the
    5' end of the mRNA via a 5'-5' triphosphate linkage.

    The cap:
    1. Protects mRNA from degradation by exonucleases
    2. Is required for ribosome recognition and translation initiation
    3. Facilitates nuclear export of mRNA

    We represent this as "m7G-" prefix for simulation purposes.

    Args:
        mrna: pre-mRNA or mRNA sequence.

    Returns:
        Capped mRNA string.
    """
    return f"m7G-{mrna}"


def add_poly_a_tail(mrna: str, tail_length: int = 200) -> str:
    """
    Simulate 3' polyadenylation.

    In real biology, ~200 adenines are added to the 3' end of mRNA
    after cleavage at the polyadenylation signal (AAUAAA).

    The poly-A tail:
    1. Protects mRNA from degradation (gets shorter over time)
    2. Aids in nuclear export
    3. Required for efficient translation
    4. Poly-A tail shortening is a clock for mRNA lifetime

    Args:
        mrna: mRNA sequence.
        tail_length: Number of A's to add (default 200, biological range 100-250).

    Returns:
        Polyadenylated mRNA string.
    """
    return mrna + ("A" * tail_length)


def full_transcription_pipeline(
    dna: DNASequence,
    strand: str = "sense",
    add_cap: bool = True,
    add_polya: bool = True,
    polya_length: int = 200,
) -> Tuple[str, dict]:
    """
    Run the complete transcription pipeline.

    Steps:
    1. Find promoter elements (informational)
    2. Transcribe DNA → pre-mRNA
    3. Add 5' cap (if requested)
    4. Add poly-A tail (if requested)

    NOTE: Splicing (intron removal) is handled separately in splicing.py
    because it's a complex process that deserves its own module.

    Args:
        dna: Input DNA sequence.
        strand: Which strand the input represents.
        add_cap: Whether to add 5' cap.
        add_polya: Whether to add poly-A tail.
        polya_length: Length of poly-A tail.

    Returns:
        Tuple of (processed_mRNA, metadata_dict).
    """
    metadata = {}

    # Step 1: Analyze promoter
    promoter_info = find_promoter_elements(dna)
    metadata["promoter_elements"] = promoter_info

    # Step 2: Transcribe
    pre_mrna = transcribe(dna, strand=strand)
    metadata["pre_mrna_length"] = len(pre_mrna)

    # Step 3: Cap
    mrna = pre_mrna
    if add_cap:
        mrna = add_five_prime_cap(mrna)
        metadata["capped"] = True

    # Step 4: Poly-A tail
    if add_polya:
        mrna = add_poly_a_tail(mrna, polya_length)
        metadata["polya_length"] = polya_length

    metadata["final_mrna_length"] = len(mrna)
    logger.info(
        "Full transcription pipeline complete: %d nt DNA → %d nt mRNA",
        len(dna), len(mrna),
    )

    return mrna, metadata
