"""
ADNP BioML — Dataset Builder
===============================
Build labeled datasets for ML training from raw variant data.

THIS IS THE MOST CRITICAL MODULE IN THE PIPELINE.
Everything else — features, models, evaluation — is useless without
a properly constructed, biologically valid dataset.

DATASET CONSTRUCTION STRATEGY:
1. Fetch the wild-type ADNP protein sequence from UniProt (Q9NQI0)
2. Fetch all ADNP variants from ClinVar
3. For each variant:
   a. Apply the mutation to the wild-type sequence
   b. Generate the full mutant protein sequence
   c. Assign a label: 1 (pathogenic) or 0 (benign)
4. Add the wild-type as a benign reference
5. Split into train/test with stratification

WHY NOT JUST USE RAW FASTA FILES LIKE YOUR NOTEBOOK?
Your notebook treated each LINE of a FASTA file as a separate "sequence,"
including header lines (">NP_001122390.2 MARK3 [organism=Homo sapiens]").
TF-IDF then learned to distinguish headers from sequences — which is
text classification, NOT protein analysis. This module fixes that by:
1. Properly parsing FASTA (headers vs sequences)
2. Validating sequences (only valid amino acids)
3. Generating biologically meaningful mutant sequences
4. Providing proper labels from ClinVar clinical significance
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.biology.protein import ProteinSequence
from src.common.config import get_config
from src.common.logging import get_logger
from src.common.types import (
    BiologicalSequence,
    ClinicalSignificance,
    MutantSequence,
    MutationType,
    SequenceType,
    Variant,
)

logger = get_logger(__name__)


def parse_fasta(filepath: str) -> List[BiologicalSequence]:
    """
    Parse a FASTA file into BiologicalSequence objects.

    YOUR NOTEBOOK FIX:
    Your code did `data = file.readlines()` which treats each LINE
    as a separate entry. FASTA sequences can span MULTIPLE lines.
    This function correctly handles multi-line FASTA records.

    FASTA FORMAT:
        >accession description
        MFQLPVNNLGSLRKARKTVKKILSDIGLEYCKEHIEDFKQFEPNDFYLKNTTWEDVGL
        WDPSLTKNQDYRTKPFCCSACPFSSKFFSAYKSHFRNVHSEDFENRILLNCPYCTFNA
        ...

    Args:
        filepath: Path to the FASTA file.

    Returns:
        List of BiologicalSequence objects.
    """
    sequences = []
    current_header = ""
    current_sequence_parts: List[str] = []

    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                # Save the previous sequence (if any)
                if current_header and current_sequence_parts:
                    full_seq = "".join(current_sequence_parts)
                    seq_type = _detect_sequence_type(full_seq)
                    accession = current_header.split()[0] if current_header else None
                    description = " ".join(current_header.split()[1:]) if current_header else None

                    sequences.append(BiologicalSequence(
                        sequence=full_seq,
                        seq_type=seq_type,
                        accession=accession,
                        description=description,
                    ))

                # Start new record
                current_header = line[1:]  # Remove '>'
                current_sequence_parts = []
            else:
                # This is a sequence line — append to current record
                # Remove any whitespace or numbers (some FASTA files have line numbers)
                clean_line = "".join(c for c in line if c.isalpha() or c == "*")
                current_sequence_parts.append(clean_line.upper())

    # Don't forget the last record!
    if current_header and current_sequence_parts:
        full_seq = "".join(current_sequence_parts)
        seq_type = _detect_sequence_type(full_seq)
        accession = current_header.split()[0] if current_header else None
        description = " ".join(current_header.split()[1:]) if current_header else None

        sequences.append(BiologicalSequence(
            sequence=full_seq,
            seq_type=seq_type,
            accession=accession,
            description=description,
        ))

    logger.info("Parsed %d sequences from %s", len(sequences), filepath)
    return sequences


def _detect_sequence_type(sequence: str) -> SequenceType:
    """Auto-detect whether a sequence is DNA, RNA, or Protein."""
    seq_upper = set(sequence.upper())

    # DNA: only A, T, C, G (and N)
    if seq_upper <= {"A", "T", "C", "G", "N"}:
        return SequenceType.DNA
    # RNA: only A, U, C, G (and N)
    elif seq_upper <= {"A", "U", "C", "G", "N"}:
        return SequenceType.RNA
    # Protein: contains amino acid letters not in DNA/RNA
    else:
        return SequenceType.PROTEIN


def validate_protein_sequence(sequence: str) -> Tuple[bool, List[str]]:
    """
    Validate a protein sequence for ML readiness.

    Checks:
    1. Non-empty
    2. Contains only valid amino acid characters
    3. Starts with Methionine (M) — optional but expected
    4. No internal stop codons (*)
    5. Reasonable length

    Args:
        sequence: Protein sequence string.

    Returns:
        Tuple of (is_valid, list_of_issues).
    """
    from src.common.constants import AMINO_ACIDS
    issues = []

    if not sequence:
        issues.append("Empty sequence")
        return False, issues

    invalid_chars = set(sequence.upper()) - set(AMINO_ACIDS) - {"X", "*", "-"}
    if invalid_chars:
        issues.append(f"Invalid characters: {invalid_chars}")

    if not sequence.startswith("M"):
        issues.append("Does not start with Methionine (M)")

    if "*" in sequence[:-1]:  # Internal stop codon (not at the end)
        issues.append(f"Internal stop codon at position {sequence.index('*') + 1}")

    if len(sequence) < 10:
        issues.append(f"Sequence too short ({len(sequence)} aa)")
    elif len(sequence) > 50000:
        issues.append(f"Sequence suspiciously long ({len(sequence)} aa)")

    return len(issues) == 0, issues


def deduplicate_sequences(
    sequences: List[BiologicalSequence],
) -> List[BiologicalSequence]:
    """
    Remove duplicate sequences, keeping the first occurrence.

    Args:
        sequences: List of sequences (may contain duplicates).

    Returns:
        Deduplicated list.
    """
    seen = set()
    unique = []
    for seq in sequences:
        if seq.sequence not in seen:
            seen.add(seq.sequence)
            unique.append(seq)
    removed = len(sequences) - len(unique)
    if removed > 0:
        logger.info("Removed %d duplicate sequences (%d → %d)", removed, len(sequences), len(unique))
    return unique


def generate_mutant_sequences(
    wildtype_seq: str,
    variants: List[Variant],
) -> List[MutantSequence]:
    """
    Generate full-length mutant protein sequences by applying variants.

    For each variant:
    1. If MISSENSE: Replace the amino acid at the variant position
    2. If NONSENSE: Truncate the protein at the variant position
    3. If FRAMESHIFT: Not directly applicable at protein level
       (would need DNA-level analysis)

    Args:
        wildtype_seq: Wild-type protein sequence.
        variants: List of Variant objects from ClinVar.

    Returns:
        List of MutantSequence objects.
    """
    wt = ProteinSequence(wildtype_seq, name="ADNP_wildtype")
    mutants = []
    skipped = 0

    for variant in variants:
        try:
            if variant.position < 1 or variant.position > len(wt):
                logger.debug(
                    "Skipping variant at position %d (protein length %d)",
                    variant.position, len(wt),
                )
                skipped += 1
                continue

            if variant.mutation_type == MutationType.MISSENSE:
                mutant = wt.apply_mutation(variant.position, variant.alternate)
                mutants.append(MutantSequence(
                    sequence=mutant.sequence,
                    variant=variant,
                    wildtype_sequence=wildtype_seq,
                    accession=f"ADNP_{variant.hgvs_protein or f'{variant.reference}{variant.position}{variant.alternate}'}",
                ))

            elif variant.mutation_type == MutationType.NONSENSE:
                mutant = wt.apply_truncation(variant.position)
                mutants.append(MutantSequence(
                    sequence=mutant.sequence,
                    variant=variant,
                    wildtype_sequence=wildtype_seq,
                    accession=f"ADNP_{variant.hgvs_protein or f'{variant.reference}{variant.position}*'}",
                ))

            elif variant.mutation_type in (MutationType.UNKNOWN, MutationType.SILENT):
                # For silent mutations, the protein doesn't change
                if variant.mutation_type == MutationType.SILENT:
                    mutants.append(MutantSequence(
                        sequence=wildtype_seq,  # Same as wildtype
                        variant=variant,
                        wildtype_sequence=wildtype_seq,
                        accession=f"ADNP_silent_{variant.position}",
                    ))

            else:
                skipped += 1

        except Exception as e:
            logger.warning("Failed to apply variant %s: %s", variant, e)
            skipped += 1

    logger.info(
        "Generated %d mutant sequences from %d variants (%d skipped)",
        len(mutants), len(variants), skipped,
    )
    return mutants


def build_ml_dataset(
    wildtype_seq: str,
    variants: List[Variant],
    include_wildtype: bool = True,
) -> pd.DataFrame:
    """
    Build a complete ML-ready dataset from variants.

    This is the MAIN entry point for dataset construction.

    The resulting DataFrame has columns:
    - sequence: Full protein sequence
    - label: 1 (pathogenic) or 0 (benign) — None for VUS
    - accession: Sequence identifier
    - mutation_type: Type of mutation
    - position: Mutation position
    - reference_aa: Reference amino acid
    - alternate_aa: Alternate amino acid
    - hgvs: HGVS notation
    - clinical_significance: Original ClinVar classification

    Args:
        wildtype_seq: Wild-type ADNP protein sequence.
        variants: List of Variant objects from ClinVar.
        include_wildtype: Whether to include wild-type as a benign sample.

    Returns:
        pandas DataFrame ready for feature engineering.
    """
    # Generate mutant sequences
    mutants = generate_mutant_sequences(wildtype_seq, variants)

    records = []

    # Add wild-type as benign reference
    if include_wildtype:
        records.append({
            "sequence": wildtype_seq,
            "label": 0,  # Benign (it's the normal protein)
            "accession": "ADNP_wildtype",
            "mutation_type": "wildtype",
            "position": 0,
            "reference_aa": "-",
            "alternate_aa": "-",
            "hgvs": "wildtype",
            "clinical_significance": "Benign",
            "sequence_length": len(wildtype_seq),
        })

    # Add mutant sequences
    for mutant in mutants:
        label = mutant.label
        if label is None:
            continue  # Skip VUS and unclassified for now

        records.append({
            "sequence": mutant.sequence,
            "label": label,
            "accession": mutant.accession or "unknown",
            "mutation_type": mutant.variant.mutation_type.value,
            "position": mutant.variant.position,
            "reference_aa": mutant.variant.reference,
            "alternate_aa": mutant.variant.alternate,
            "hgvs": mutant.variant.hgvs_protein or "",
            "clinical_significance": mutant.variant.clinical_significance.value,
            "sequence_length": len(mutant.sequence),
        })

    df = pd.DataFrame(records)

    # Log dataset statistics
    if len(df) > 0:
        label_counts = df["label"].value_counts().to_dict()
        logger.info(
            "Built ML dataset: %d samples (Pathogenic: %d, Benign: %d)",
            len(df),
            label_counts.get(1, 0),
            label_counts.get(0, 0),
        )
        logger.info(
            "Mutation types: %s",
            df["mutation_type"].value_counts().to_dict(),
        )
    else:
        logger.warning("Dataset is empty! Check variant data.")

    return df


def save_dataset(df: pd.DataFrame, output_dir: str, name: str = "adnp_dataset") -> Path:
    """
    Save the dataset to disk in multiple formats.

    Args:
        df: Dataset DataFrame.
        output_dir: Output directory.
        name: Base name for the files.

    Returns:
        Path to the saved CSV file.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save as CSV (human readable)
    csv_path = out_path / f"{name}.csv"
    df.to_csv(csv_path, index=False)

    # Save as Parquet (efficient for large datasets)
    parquet_path = out_path / f"{name}.parquet"
    df.to_parquet(parquet_path, index=False)

    # Save metadata
    metadata = {
        "total_samples": len(df),
        "label_distribution": df["label"].value_counts().to_dict(),
        "mutation_types": df["mutation_type"].value_counts().to_dict(),
        "sequence_length_stats": {
            "mean": float(df["sequence_length"].mean()),
            "min": int(df["sequence_length"].min()),
            "max": int(df["sequence_length"].max()),
        },
    }
    meta_path = out_path / f"{name}_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Dataset saved: %s (%d samples)", csv_path, len(df))
    return csv_path
