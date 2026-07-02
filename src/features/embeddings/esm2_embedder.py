"""
ADNP BioML — ESM-2 Protein Embeddings
========================================
Generate protein sequence embeddings using Meta's ESM-2 model.

WHAT IS ESM-2?
ESM-2 (Evolutionary Scale Modeling 2) is a protein language model
trained by Meta AI on 250 million protein sequences from UniRef.
It learned the "grammar" of proteins — which amino acid combinations
are favored by evolution, which positions are conserved, what secondary
structures look like in sequence space.

WHY ESM-2 OVER ProtBERT?
1. Better performance on benchmarks (contact prediction, fold prediction)
2. Available in multiple sizes (8M to 15B parameters)
3. Active development and community support
4. Superior zero-shot variant effect prediction

HOW WE USE IT:
1. Feed a protein sequence into ESM-2
2. Extract the hidden-state vectors from the last layer
3. Average across all positions → one vector per protein
4. This vector captures evolutionary and structural features
   that classical features (AAC, DPC, etc.) cannot

MODELS AVAILABLE:
- esm2_t6_8M_UR50D:   6 layers,   8M params, 320-dim embeddings  (CPU OK)
- esm2_t12_35M_UR50D: 12 layers,  35M params, 480-dim embeddings
- esm2_t30_150M_UR50D: 30 layers, 150M params, 640-dim embeddings
- esm2_t33_650M_UR50D: 33 layers, 650M params, 1280-dim embeddings (GPU recommended)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.common.config import get_config
from src.common.logging import get_logger

logger = get_logger(__name__)


class ESM2Embedder:
    """
    Generate protein embeddings using ESM-2.

    USAGE:
        embedder = ESM2Embedder()
        embedding = embedder.embed_single("MFQLPVNN...")  # shape: (320,)
        embeddings = embedder.embed_batch(["SEQ1...", "SEQ2..."])
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize the ESM-2 embedder.

        Args:
            model_name: ESM-2 model name. Default from config.
            device: "cpu", "cuda", or "auto". Default from config.
            cache_dir: Directory to cache computed embeddings.
        """
        cfg = get_config()
        self.model_name = model_name or cfg.features.embeddings.model
        self.cache_dir = Path(cache_dir or cfg.output.embeddings_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_length = cfg.features.embeddings.max_length
        self.batch_size = cfg.features.embeddings.batch_size

        # Determine device
        device_str = device or cfg.features.embeddings.device
        if device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)

        logger.info(
            "ESM-2 Embedder: model=%s, device=%s, max_length=%d",
            self.model_name, self.device, self.max_length,
        )

        self.model = None
        self.alphabet = None
        self.batch_converter = None
        self._embedding_dim: Optional[int] = None

    def _load_model(self) -> None:
        """Lazy-load the ESM-2 model (only when first needed)."""
        if self.model is not None:
            return

        logger.info("Loading ESM-2 model: %s (this may take a moment)...", self.model_name)

        try:
            import esm as esm_module
            self.model, self.alphabet = esm_module.pretrained.load_model_and_alphabet(
                self.model_name
            )
        except ImportError:
            # Fall back to using torch hub
            logger.info("esm package not found, using torch.hub...")
            self.model, self.alphabet = torch.hub.load(
                "facebookresearch/esm:main",
                self.model_name,
            )

        self.batch_converter = self.alphabet.get_batch_converter()
        self.model = self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode (no dropout)

        # Determine embedding dimension
        self._embedding_dim = self.model.embed_dim if hasattr(self.model, 'embed_dim') else 320

        logger.info(
            "ESM-2 model loaded: %s (%d-dim embeddings, device=%s)",
            self.model_name, self._embedding_dim, self.device,
        )

    @property
    def embedding_dim(self) -> int:
        """Get the embedding dimension of the loaded model."""
        if self._embedding_dim is None:
            self._load_model()
        return self._embedding_dim or 320

    def _get_cache_key(self, sequence: str) -> str:
        """Generate a cache key for a sequence."""
        hash_val = hashlib.md5(f"{self.model_name}:{sequence}".encode()).hexdigest()
        return hash_val

    def _load_from_cache(self, cache_key: str) -> Optional[np.ndarray]:
        """Load an embedding from cache if available."""
        cache_file = self.cache_dir / f"{cache_key}.npy"
        if cache_file.exists():
            return np.load(cache_file)
        return None

    def _save_to_cache(self, cache_key: str, embedding: np.ndarray) -> None:
        """Save an embedding to cache."""
        cache_file = self.cache_dir / f"{cache_key}.npy"
        np.save(cache_file, embedding)

    def embed_single(
        self,
        sequence: str,
        use_cache: bool = True,
    ) -> np.ndarray:
        """
        Generate embedding for a single protein sequence.

        The embedding is the MEAN of per-residue representations
        from the last layer of ESM-2.

        WHY MEAN POOLING?
        Each residue gets its own representation vector. We need ONE
        vector per protein for ML. Options:
        1. Mean pooling (average all residues) — most common, robust
        2. CLS token — works for some models but not ESM-2
        3. Max pooling — can overemphasize outlier positions
        We use mean pooling as it's the standard in the field.

        Args:
            sequence: Protein sequence string.
            use_cache: Whether to check/save cache.

        Returns:
            numpy array of shape (embedding_dim,).
        """
        # Check cache
        if use_cache:
            cache_key = self._get_cache_key(sequence)
            cached = self._load_from_cache(cache_key)
            if cached is not None:
                return cached

        self._load_model()

        # Truncate if too long
        seq = sequence[:self.max_length]

        # Prepare data for ESM-2
        data = [("protein", seq)]
        _, _, batch_tokens = self.batch_converter(data)
        batch_tokens = batch_tokens.to(self.device)

        # Extract embeddings
        with torch.no_grad():
            results = self.model(batch_tokens, repr_layers=[self.model.num_layers])
            token_representations = results["representations"][self.model.num_layers]

        # Mean pooling over sequence positions (exclude special tokens)
        # ESM-2 adds <cls> at position 0 and <eos> at the end
        sequence_representation = token_representations[0, 1:len(seq) + 1].mean(0)
        embedding = sequence_representation.cpu().numpy()

        # Cache
        if use_cache:
            self._save_to_cache(cache_key, embedding)

        return embedding

    def embed_batch(
        self,
        sequences: List[str],
        use_cache: bool = True,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Generate embeddings for multiple sequences.

        Processes sequences in batches for efficiency.

        Args:
            sequences: List of protein sequences.
            use_cache: Whether to use caching.
            show_progress: Whether to log progress.

        Returns:
            numpy array of shape (n_sequences, embedding_dim).
        """
        self._load_model()
        embeddings = []
        total = len(sequences)

        for i in range(0, total, self.batch_size):
            batch_seqs = sequences[i:i + self.batch_size]

            if show_progress:
                logger.info(
                    "Embedding batch %d/%d (%d-%d of %d sequences)",
                    i // self.batch_size + 1,
                    (total + self.batch_size - 1) // self.batch_size,
                    i + 1, min(i + self.batch_size, total), total,
                )

            for seq in batch_seqs:
                emb = self.embed_single(seq, use_cache=use_cache)
                embeddings.append(emb)

        return np.array(embeddings)

    def get_feature_names(self) -> List[str]:
        """Get feature names for the embedding dimensions."""
        return [f"ESM2_{i}" for i in range(self.embedding_dim)]
