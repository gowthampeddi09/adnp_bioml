"""
ADNP BioML — ClinVar Data Client
===================================
Fetch clinical variant data from NCBI ClinVar.

BIOLOGY LESSON — ClinVar:
ClinVar is NCBI's database of relationships between genetic variants
and clinical significance. For each variant, ClinVar provides:
1. The variant itself (e.g., NM_015339.5:c.2157C>A → p.Tyr719*)
2. Clinical significance (Pathogenic, Benign, Uncertain, etc.)
3. Associated conditions (e.g., Helsmoortel-Van der Aa syndrome)
4. Evidence (publications, submitting labs)

WHY ClinVar IS OUR PRIMARY DATA SOURCE:
ClinVar is the gold standard for classifying variants as pathogenic
or benign. For ADNP, it contains ~150-200 variants with clinical
annotations. This is our LABELED DATASET for ML classification.

DATA FLOW:
ClinVar → Variant records → Filter by gene (ADNP) →
Extract position/reference/alternate → Generate mutant sequences →
Label (pathogenic vs benign) → ML training data
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import requests

from src.common.config import get_config
from src.common.logging import get_logger
from src.common.types import (
    ClinicalSignificance,
    MutationType,
    Variant,
)

logger = get_logger(__name__)

# ClinVar Entrez search URL
CLINVAR_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
CLINVAR_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
CLINVAR_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


class ClinVarClient:
    """
    Client for fetching variant data from ClinVar.

    USAGE:
        client = ClinVarClient()
        variants = client.fetch_adnp_variants()
        pathogenic = [v for v in variants if v.is_pathogenic]
    """

    def __init__(
        self,
        email: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        cfg = get_config()
        self.email = email or cfg.data.ncbi.email
        self.api_key = api_key or cfg.data.ncbi.api_key
        self.gene = cfg.data.clinvar.gene

        self.session = requests.Session()
        self.base_params = {"tool": "adnp_bioml", "email": self.email}
        if self.api_key:
            self.base_params["api_key"] = self.api_key

        logger.info("ClinVar client initialized for gene: %s", self.gene)

    def fetch_variant_ids(
        self,
        gene: Optional[str] = None,
        max_results: int = 500,
    ) -> List[str]:
        """
        Search ClinVar for all variant IDs associated with a gene.

        Args:
            gene: Gene symbol (default: from config, "ADNP").
            max_results: Maximum variants to retrieve.

        Returns:
            List of ClinVar variation IDs.
        """
        gene = gene or self.gene
        query = f"{gene}[gene] AND single_gene[prop]"

        params = {
            **self.base_params,
            "db": "clinvar",
            "term": query,
            "retmax": max_results,
            "retmode": "json",
        }

        logger.info("Searching ClinVar for %s variants...", gene)
        response = self.session.get(CLINVAR_ESEARCH, params=params)
        response.raise_for_status()

        data = response.json()
        id_list = data.get("esearchresult", {}).get("idlist", [])
        total = data.get("esearchresult", {}).get("count", "0")

        logger.info("Found %s total ClinVar entries for %s (retrieved %d)", total, gene, len(id_list))
        return id_list

    def fetch_variant_details(
        self,
        variant_ids: List[str],
        batch_size: int = 50,
    ) -> List[Variant]:
        """
        Fetch detailed information for a list of ClinVar variant IDs.

        Args:
            variant_ids: List of ClinVar variation IDs.
            batch_size: How many to fetch per API call.

        Returns:
            List of Variant objects with clinical annotations.
        """
        variants = []

        for i in range(0, len(variant_ids), batch_size):
            batch = variant_ids[i:i + batch_size]
            logger.info(
                "Fetching variant details batch %d/%d (%d variants)...",
                i // batch_size + 1,
                (len(variant_ids) + batch_size - 1) // batch_size,
                len(batch),
            )

            params = {
                **self.base_params,
                "db": "clinvar",
                "id": ",".join(batch),
                "retmode": "json",
            }

            try:
                response = self.session.get(CLINVAR_ESUMMARY, params=params)
                response.raise_for_status()
                data = response.json()

                result = data.get("result", {})
                for vid in batch:
                    if vid in result:
                        variant = self._parse_variant_summary(result[vid], vid)
                        if variant:
                            variants.append(variant)

            except Exception as e:
                logger.error("Failed to fetch batch: %s", e)

            # Respect NCBI rate limits
            time.sleep(0.4 if not self.api_key else 0.15)

        logger.info("Parsed %d variants from ClinVar", len(variants))
        return variants

    def _parse_variant_summary(
        self,
        record: Dict,
        variant_id: str,
    ) -> Optional[Variant]:
        """
        Parse a ClinVar eSummary record into a Variant object.

        Args:
            record: ClinVar JSON record.
            variant_id: ClinVar variation ID.

        Returns:
            Variant object, or None if parsing fails.
        """
        try:
            # Extract clinical significance
            germline_class = record.get("germline_classification", {})
            clin_sig_str = germline_class.get("description")
            if not clin_sig_str:
                clin_sig_str = record.get("clinical_significance", {}).get("description", "not provided")
            clin_sig = self._map_clinical_significance(clin_sig_str)

            # Extract protein change from title or variation set
            title = record.get("title", "")
            protein_change = self._extract_protein_change(title)

            if protein_change is None:
                # Try from genes field
                genes = record.get("genes", [])
                if genes:
                    gene_info = genes[0] if isinstance(genes, list) else genes
                    # Gene info might not have protein change directly
                    pass

            # Build variant
            position = 0
            ref_aa = ""
            alt_aa = ""
            mut_type = MutationType.UNKNOWN
            hgvs_protein = None

            if protein_change:
                position, ref_aa, alt_aa, mut_type, hgvs_protein = protein_change

            variant = Variant(
                position=position,
                reference=ref_aa,
                alternate=alt_aa,
                mutation_type=mut_type,
                clinical_significance=clin_sig,
                hgvs_protein=hgvs_protein,
                clinvar_id=variant_id,
                source="ClinVar",
            )

            return variant

        except Exception as e:
            logger.debug("Failed to parse variant %s: %s", variant_id, e)
            return None

    @staticmethod
    def _map_clinical_significance(sig_str: str) -> ClinicalSignificance:
        """Map ClinVar significance string to enum."""
        sig_lower = sig_str.lower()
        if "pathogenic" in sig_lower and "likely" not in sig_lower:
            return ClinicalSignificance.PATHOGENIC
        elif "likely pathogenic" in sig_lower:
            return ClinicalSignificance.LIKELY_PATHOGENIC
        elif "benign" in sig_lower and "likely" not in sig_lower:
            return ClinicalSignificance.BENIGN
        elif "likely benign" in sig_lower:
            return ClinicalSignificance.LIKELY_BENIGN
        elif "uncertain" in sig_lower:
            return ClinicalSignificance.UNCERTAIN
        elif "conflicting" in sig_lower:
            return ClinicalSignificance.CONFLICTING
        return ClinicalSignificance.NOT_PROVIDED

    @staticmethod
    def _extract_protein_change(
        title: str,
    ) -> Optional[Tuple[int, str, str, MutationType, str]]:
        """
        Extract protein-level mutation from a ClinVar variant title.

        Examples:
            "NM_015339.5(ADNP):c.2157C>A (p.Tyr719Ter)" → position=719, ref=Y, alt=*, nonsense
            "NM_015339.5(ADNP):c.1223A>G (p.Asp408Gly)" → position=408, ref=D, alt=G, missense

        Returns:
            Tuple of (position, ref_aa, alt_aa, mutation_type, hgvs_string) or None.
        """
        from src.common.constants import THREE_TO_ONE

        # Pattern: p.Xxx123Yyy or p.Xxx123Ter or p.Xxx123*
        pattern = r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*|Ter|=)"
        match = re.search(pattern, title)
        if not match:
            # Try shorter pattern: p.X123Y
            pattern2 = r"p\.([A-Z])(\d+)([A-Z\*=])"
            match2 = re.search(pattern2, title)
            if match2:
                ref = match2.group(1)
                pos = int(match2.group(2))
                alt = match2.group(3)
                if alt == "*":
                    mut_type = MutationType.NONSENSE
                elif ref == alt or alt == "=":
                    mut_type = MutationType.SILENT
                else:
                    mut_type = MutationType.MISSENSE
                hgvs = f"p.{ref}{pos}{alt}"
                return (pos, ref, alt, mut_type, hgvs)
            return None

        ref_3letter = match.group(1)
        position = int(match.group(2))
        alt_3letter = match.group(3)

        ref_1letter = THREE_TO_ONE.get(ref_3letter, "X")
        if alt_3letter in ("Ter", "*"):
            alt_1letter = "*"
        elif alt_3letter == "=":
            alt_1letter = ref_1letter  # Synonymous
        else:
            alt_1letter = THREE_TO_ONE.get(alt_3letter, "X")

        # Classify mutation type
        if alt_1letter == "*":
            mut_type = MutationType.NONSENSE
        elif ref_1letter == alt_1letter:
            mut_type = MutationType.SILENT
        else:
            mut_type = MutationType.MISSENSE

        hgvs = f"p.{ref_3letter}{position}{alt_3letter}"
        return (position, ref_1letter, alt_1letter, mut_type, hgvs)

    def fetch_adnp_variants(self) -> List[Variant]:
        """
        Convenience method: Fetch all ADNP variants from ClinVar.

        Returns:
            List of Variant objects for ADNP.
        """
        ids = self.fetch_variant_ids("ADNP")
        return self.fetch_variant_details(ids)
