"""
ADNP BioML — NCBI Data Client
================================
Fetch gene and protein data from NCBI databases.

NCBI (National Center for Biotechnology Information) hosts the world's
largest collection of biological sequence data.

DATABASES WE USE:
1. Gene: Gene records with genomic coordinates, function, expression
2. Protein: Protein sequences in FASTA format
3. Nucleotide: DNA/RNA sequences
4. ClinVar: Clinical significance of genetic variants (separate module)

API: Entrez Programming Utilities (E-utilities)
https://www.ncbi.nlm.nih.gov/books/NBK25501/

RATE LIMITS:
- Without API key: 3 requests/second
- With API key: 10 requests/second
- NCBI requires an email address for all Entrez requests
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

from Bio import Entrez, SeqIO
from Bio.Seq import Seq

from src.common.config import get_config
from src.common.logging import get_logger
from src.common.types import BiologicalSequence, SequenceType

logger = get_logger(__name__)


class NCBIClient:
    """
    Client for fetching data from NCBI databases.

    USAGE:
        client = NCBIClient()
        protein = client.fetch_protein_sequence("NP_056154.2")
        gene_info = client.fetch_gene_info(23394)  # ADNP gene ID
    """

    def __init__(
        self,
        email: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        cfg = get_config()
        self.email = email or cfg.data.ncbi.email
        self.api_key = api_key or cfg.data.ncbi.api_key
        self.max_retries = cfg.data.ncbi.max_retries
        self.retry_delay = cfg.data.ncbi.retry_delay

        # Configure Biopython Entrez
        Entrez.email = self.email
        if self.api_key:
            Entrez.api_key = self.api_key

        logger.info("NCBI client initialized (email: %s)", self.email)

    def _retry_request(self, func, *args, **kwargs):
        """Execute an Entrez request with retry logic."""
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if attempt < self.max_retries - 1:
                    logger.warning(
                        "NCBI request failed (attempt %d/%d): %s. Retrying in %ds...",
                        attempt + 1, self.max_retries, e, self.retry_delay,
                    )
                    time.sleep(self.retry_delay)
                else:
                    logger.error("NCBI request failed after %d attempts: %s", self.max_retries, e)
                    raise

    def fetch_protein_sequence(
        self,
        accession: str,
    ) -> BiologicalSequence:
        """
        Fetch a protein sequence from NCBI by accession number.

        Args:
            accession: NCBI protein accession (e.g., "NP_056154.2" for ADNP).

        Returns:
            BiologicalSequence with the protein data.

        Example:
            >>> client = NCBIClient()
            >>> adnp = client.fetch_protein_sequence("NP_056154.2")
            >>> len(adnp)  # Should be 1102 for ADNP
            1102
        """
        logger.info("Fetching protein sequence: %s", accession)

        handle = self._retry_request(
            Entrez.efetch,
            db="protein",
            id=accession,
            rettype="fasta",
            retmode="text",
        )

        record = SeqIO.read(handle, "fasta")
        handle.close()

        seq = BiologicalSequence(
            sequence=str(record.seq),
            seq_type=SequenceType.PROTEIN,
            accession=accession,
            description=record.description,
            organism="Homo sapiens",
        )

        logger.info(
            "Fetched protein %s: %d amino acids (%s)",
            accession, len(seq), record.description[:80],
        )
        return seq

    def fetch_nucleotide_sequence(
        self,
        accession: str,
    ) -> BiologicalSequence:
        """
        Fetch a nucleotide (DNA/RNA) sequence from NCBI.

        Args:
            accession: NCBI nucleotide accession (e.g., "NM_015339.5" for ADNP mRNA).

        Returns:
            BiologicalSequence with the nucleotide data.
        """
        logger.info("Fetching nucleotide sequence: %s", accession)

        handle = self._retry_request(
            Entrez.efetch,
            db="nucleotide",
            id=accession,
            rettype="fasta",
            retmode="text",
        )

        record = SeqIO.read(handle, "fasta")
        handle.close()

        seq_str = str(record.seq)
        seq_type = SequenceType.RNA if "U" in seq_str else SequenceType.DNA

        seq = BiologicalSequence(
            sequence=seq_str,
            seq_type=seq_type,
            accession=accession,
            description=record.description,
        )

        logger.info("Fetched nucleotide %s: %d bases", accession, len(seq))
        return seq

    def fetch_gene_info(
        self,
        gene_id: int,
    ) -> Dict:
        """
        Fetch gene information from NCBI Gene database.

        Args:
            gene_id: NCBI Gene ID (e.g., 23394 for ADNP).

        Returns:
            Dictionary with gene metadata.
        """
        logger.info("Fetching gene info: %d", gene_id)

        handle = self._retry_request(
            Entrez.efetch,
            db="gene",
            id=str(gene_id),
            rettype="xml",
        )

        records = Entrez.read(handle)
        handle.close()

        if not records:
            raise ValueError(f"No gene found with ID {gene_id}")

        # Parse the gene record
        gene_record = records[0]
        info = {
            "gene_id": gene_id,
            "symbol": gene_record.get("Entrezgene_gene", {}).get("Gene-ref", {}).get("Gene-ref_locus", ""),
            "description": gene_record.get("Entrezgene_gene", {}).get("Gene-ref", {}).get("Gene-ref_desc", ""),
        }

        logger.info("Gene info retrieved: %s", info.get("symbol", "unknown"))
        return info

    def search_protein_variants(
        self,
        gene_name: str,
        organism: str = "Homo sapiens",
        max_results: int = 100,
    ) -> List[BiologicalSequence]:
        """
        Search for all protein isoforms/variants of a gene.

        This fetches all RefSeq protein sequences for a given gene,
        including predicted (XP_) and validated (NP_) isoforms.

        Args:
            gene_name: Gene symbol (e.g., "ADNP").
            organism: Organism name.
            max_results: Maximum number of results to return.

        Returns:
            List of BiologicalSequence objects.
        """
        query = f"{gene_name}[Gene Name] AND {organism}[Organism] AND refseq[Filter]"
        logger.info("Searching NCBI proteins: %s", query)

        # Search
        handle = self._retry_request(
            Entrez.esearch,
            db="protein",
            term=query,
            retmax=max_results,
        )
        search_results = Entrez.read(handle)
        handle.close()

        id_list = search_results.get("IdList", [])
        if not id_list:
            logger.warning("No protein sequences found for %s", gene_name)
            return []

        logger.info("Found %d protein sequences for %s", len(id_list), gene_name)

        # Fetch sequences
        handle = self._retry_request(
            Entrez.efetch,
            db="protein",
            id=",".join(id_list),
            rettype="fasta",
            retmode="text",
        )

        sequences = []
        for record in SeqIO.parse(handle, "fasta"):
            sequences.append(BiologicalSequence(
                sequence=str(record.seq),
                seq_type=SequenceType.PROTEIN,
                accession=record.id,
                description=record.description,
                gene_name=gene_name,
                organism=organism,
            ))

        handle.close()
        logger.info("Fetched %d protein sequences for %s", len(sequences), gene_name)
        return sequences

    def save_sequences_fasta(
        self,
        sequences: List[BiologicalSequence],
        output_path: str,
    ) -> Path:
        """
        Save sequences to a FASTA file.

        Args:
            sequences: List of BiologicalSequence objects.
            output_path: Path to save the FASTA file.

        Returns:
            Path to the saved file.
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            for seq in sequences:
                header = seq.accession or "unknown"
                if seq.description:
                    header = f"{header} {seq.description}"
                f.write(f">{header}\n")
                # Write sequence in 80-character lines (standard FASTA format)
                for i in range(0, len(seq.sequence), 80):
                    f.write(f"{seq.sequence[i:i+80]}\n")

        logger.info("Saved %d sequences to %s", len(sequences), path)
        return path
