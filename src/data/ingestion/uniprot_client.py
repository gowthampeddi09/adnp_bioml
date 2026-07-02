"""
ADNP BioML — UniProt Data Client
===================================
Fetch protein annotations, domains, and features from UniProt.

UniProt is the most comprehensive curated protein database.
For ADNP (Q9NQI0), UniProt provides:
1. The canonical protein sequence (1102 amino acids)
2. All known domains and their exact positions
3. Post-translational modifications
4. Gene Ontology (GO) annotations
5. Cross-references to PDB, Pfam, InterPro
6. Mutagenesis data from literature
"""

from __future__ import annotations

from typing import Dict, List, Optional

import requests

from src.common.config import get_config
from src.common.logging import get_logger
from src.common.types import BiologicalSequence, ProteinDomain, SequenceType

logger = get_logger(__name__)


class UniProtClient:
    """
    Client for fetching protein data from UniProt.

    Uses the UniProt REST API (2023+ version).
    https://rest.uniprot.org/
    """

    def __init__(self, base_url: Optional[str] = None):
        cfg = get_config()
        self.base_url = base_url or cfg.data.uniprot.base_url
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "ADNP-BioML/1.0 (bioinformatics research)",
        })
        logger.info("UniProt client initialized (base: %s)", self.base_url)

    def fetch_protein(self, accession: str) -> Dict:
        """
        Fetch complete protein entry from UniProt.

        Args:
            accession: UniProt accession (e.g., "Q9NQI0" for ADNP).

        Returns:
            Full UniProt JSON record.
        """
        url = f"{self.base_url}/uniprotkb/{accession}.json"
        logger.info("Fetching UniProt entry: %s", accession)

        response = self.session.get(url)
        response.raise_for_status()

        data = response.json()
        logger.info(
            "Fetched UniProt %s: %s (%s)",
            accession,
            data.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value", "unknown"),
            data.get("organism", {}).get("scientificName", "unknown"),
        )
        return data

    def get_sequence(self, accession: str) -> BiologicalSequence:
        """
        Get the canonical protein sequence.

        Args:
            accession: UniProt accession.

        Returns:
            BiologicalSequence with protein data.
        """
        data = self.fetch_protein(accession)
        sequence = data.get("sequence", {}).get("value", "")

        if not sequence:
            raise ValueError(f"No sequence found for UniProt {accession}")

        gene_name = ""
        genes = data.get("genes", [])
        if genes:
            gene_name = genes[0].get("geneName", {}).get("value", "")

        organism = data.get("organism", {}).get("scientificName", "unknown")

        return BiologicalSequence(
            sequence=sequence,
            seq_type=SequenceType.PROTEIN,
            accession=accession,
            description=data.get("proteinDescription", {}).get(
                "recommendedName", {}
            ).get("fullName", {}).get("value", ""),
            gene_name=gene_name,
            organism=organism,
        )

    def get_domains(self, accession: str) -> List[ProteinDomain]:
        """
        Get annotated protein domains from UniProt.

        Args:
            accession: UniProt accession.

        Returns:
            List of ProteinDomain objects.
        """
        data = self.fetch_protein(accession)
        features = data.get("features", [])

        domains = []
        for feature in features:
            feat_type = feature.get("type", "")

            # Map UniProt feature types to our domain types
            domain_type_map = {
                "Zinc finger": "zinc_finger_c2h2",
                "DNA binding": "dna_binding",
                "Domain": "domain",
                "Region": "region",
                "Motif": "motif",
                "Compositional bias": "compositional_bias",
                "Signal peptide": "signal_peptide",
                "Transit peptide": "transit_peptide",
            }

            if feat_type in domain_type_map:
                location = feature.get("location", {})
                start = location.get("start", {}).get("value", 0)
                end = location.get("end", {}).get("value", 0)

                if start and end:
                    description = feature.get("description", "")
                    domains.append(ProteinDomain(
                        name=f"{feat_type}: {description}" if description else feat_type,
                        start=start,
                        end=end,
                        domain_type=domain_type_map[feat_type],
                        description=description,
                    ))

        logger.info("Found %d domains/features for %s", len(domains), accession)
        return domains

    def get_variants(self, accession: str) -> List[Dict]:
        """
        Get known natural variants (mutations) from UniProt.

        UniProt curates variants from literature with their
        functional effects.

        Args:
            accession: UniProt accession.

        Returns:
            List of variant dictionaries.
        """
        data = self.fetch_protein(accession)
        features = data.get("features", [])

        variants = []
        for feature in features:
            if feature.get("type") in ("Natural variant", "Mutagenesis"):
                location = feature.get("location", {})
                start = location.get("start", {}).get("value", 0)
                end = location.get("end", {}).get("value", 0)

                variants.append({
                    "type": feature.get("type"),
                    "position": start,
                    "end_position": end,
                    "description": feature.get("description", ""),
                    "alternativeSequence": feature.get("alternativeSequence", {}),
                    "evidences": feature.get("evidences", []),
                })

        logger.info("Found %d variants/mutagenesis entries for %s", len(variants), accession)
        return variants

    def get_go_annotations(self, accession: str) -> Dict[str, List[str]]:
        """
        Get Gene Ontology (GO) annotations.

        GO annotations describe:
        - Molecular Function (what the protein does)
        - Biological Process (what pathway it's in)
        - Cellular Component (where it is in the cell)

        Args:
            accession: UniProt accession.

        Returns:
            Dict with keys "molecular_function", "biological_process", "cellular_component".
        """
        data = self.fetch_protein(accession)
        cross_refs = data.get("uniProtKBCrossReferences", [])

        go_terms: Dict[str, List[str]] = {
            "molecular_function": [],
            "biological_process": [],
            "cellular_component": [],
        }

        for ref in cross_refs:
            if ref.get("database") == "GO":
                go_id = ref.get("id", "")
                properties = ref.get("properties", [])
                for prop in properties:
                    if prop.get("key") == "GoTerm":
                        term = prop.get("value", "")
                        if term.startswith("F:"):
                            go_terms["molecular_function"].append(term[2:])
                        elif term.startswith("P:"):
                            go_terms["biological_process"].append(term[2:])
                        elif term.startswith("C:"):
                            go_terms["cellular_component"].append(term[2:])

        logger.info(
            "GO annotations for %s: %d MF, %d BP, %d CC",
            accession,
            len(go_terms["molecular_function"]),
            len(go_terms["biological_process"]),
            len(go_terms["cellular_component"]),
        )
        return go_terms
