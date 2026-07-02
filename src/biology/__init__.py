"""
ADNP BioML — Biology Pipeline Package
=======================================
Models the complete biological information flow:
    DNA → Transcription → pre-mRNA → Splicing → mRNA → Translation → Protein
         → Domain Detection → Motif Scanning → Functional Annotation

Each module in this package implements one step of this flow.
Together, they form the computational biology backbone that the ML
pipeline builds on top of.

WHY BUILD THIS OURSELVES?
Yes, Biopython exists. But:
1. Understanding: You can't be a bioinformatics specialist if you don't
   understand these algorithms at the code level.
2. Control: We need ADNP-specific logic (domain positions, NAP peptide
   detection) that no general library provides.
3. Integration: Our types (BiologicalSequence, Variant) flow through
   the entire pipeline — Biopython's types don't.
4. Testing: We can validate every biological computation against
   known ADNP reference data.

We DO use Biopython where it adds genuine value (NCBI API, file I/O,
substitution matrices) — no point reimplementing network protocols.
"""
