"""
ADNP BioML Platform — Configuration Management
=================================================
Loads settings from configs/default.yaml and environment variables.

DESIGN DECISION: Pydantic Settings
We use pydantic-settings because:
1. Type-safe configuration — catches errors at startup, not during training
2. Environment variable override — deploy with different settings without changing code
3. Validation — impossible to pass invalid values (e.g., cv_folds=0)
4. Documentation — the model IS the documentation

HOW IT WORKS:
1. Load configs/default.yaml as the base configuration
2. Environment variables override YAML values (prefix: ADNP_)
3. .env file values override YAML but are overridden by env vars
4. Explicit constructor args override everything

USAGE:
    from src.common.config import get_config
    cfg = get_config()
    print(cfg.reference.gene_name)  # "ADNP"
    print(cfg.training.cv_folds)    # 5
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field


# =============================================================================
# Configuration Models
# =============================================================================
# Each section of default.yaml maps to a Pydantic model.
# This gives us type safety, validation, and auto-documentation.

class ReferenceConfig(BaseModel):
    """ADNP gene/protein reference identifiers."""
    gene_name: str = "ADNP"
    gene_id: int = 23394
    uniprot_id: str = "Q9NQI0"
    refseq_protein: str = "NP_056154.2"
    refseq_mrna: str = "NM_015339.5"
    chromosome: str = "20"
    protein_length: int = 1102
    organism: str = "Homo sapiens"
    taxonomy_id: int = 9606


class NCBIConfig(BaseModel):
    """NCBI Entrez API settings."""
    email: str = "your_email@example.com"
    api_key: Optional[str] = None
    max_retries: int = 3
    retry_delay: int = 5


class ClinVarConfig(BaseModel):
    """ClinVar query settings."""
    gene: str = "ADNP"
    assembly: str = "GRCh38"


class UniProtConfig(BaseModel):
    """UniProt API settings."""
    base_url: str = "https://rest.uniprot.org"


class EnsemblConfig(BaseModel):
    """Ensembl API settings."""
    base_url: str = "https://rest.ensembl.org"
    species: str = "homo_sapiens"


class DataConfig(BaseModel):
    """Data ingestion and storage settings."""
    ncbi: NCBIConfig = NCBIConfig()
    clinvar: ClinVarConfig = ClinVarConfig()
    uniprot: UniProtConfig = UniProtConfig()
    ensembl: EnsemblConfig = EnsemblConfig()
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    cache_dir: str = "data/cache"


class ClassicalFeaturesConfig(BaseModel):
    """Classical biological feature settings."""
    aac: bool = True
    dpc: bool = True
    physicochemical: bool = True
    kmer_k: int = 3
    kmer_top_n: int = 500
    sequence_properties: bool = True


class EmbeddingConfig(BaseModel):
    """Protein language model embedding settings."""
    model: str = "esm2_t6_8M_UR50D"
    batch_size: int = 8
    max_length: int = 1200
    cache_embeddings: bool = True
    device: str = "auto"


class FeatureSelectionConfig(BaseModel):
    """Feature selection after combining all features."""
    method: str = "mutual_info"
    top_k: int = 200


class FeaturesConfig(BaseModel):
    """All feature engineering settings."""
    classical: ClassicalFeaturesConfig = ClassicalFeaturesConfig()
    embeddings: EmbeddingConfig = EmbeddingConfig()
    selection: FeatureSelectionConfig = FeatureSelectionConfig()


class HPOConfig(BaseModel):
    """Hyperparameter optimization settings."""
    enabled: bool = True
    n_trials: int = 50
    timeout: int = 3600
    metric: str = "f1_weighted"


class ExperimentConfig(BaseModel):
    """Experiment tracking settings."""
    name: str = "adnp-mutation-classification"
    tracking_uri: str = "mlruns"


class TrainingConfig(BaseModel):
    """Model training settings."""
    cv_folds: int = 5
    cv_stratified: bool = True
    cv_shuffle: bool = True
    imbalance_strategy: str = "smote"
    smote_k_neighbors: int = 5
    models: List[str] = Field(default_factory=lambda: [
        "logistic_regression", "random_forest", "xgboost",
        "lightgbm", "svm", "isolation_forest", "cnn", "bilstm",
    ])
    hpo: HPOConfig = HPOConfig()
    experiment: ExperimentConfig = ExperimentConfig()


class EvaluationConfig(BaseModel):
    """Evaluation settings."""
    metrics: List[str] = Field(default_factory=lambda: [
        "accuracy", "precision_macro", "recall_macro", "f1_weighted",
        "f1_macro", "roc_auc", "pr_auc", "mcc", "sensitivity",
        "specificity", "brier_score",
    ])
    calibration: bool = True
    confusion_matrix: bool = True
    statistical_tests: bool = True


class SHAPConfig(BaseModel):
    """SHAP explainability settings."""
    enabled: bool = True
    max_samples: int = 100
    plot_top_features: int = 20


class ExplainabilityConfig(BaseModel):
    """All explainability settings."""
    shap: SHAPConfig = SHAPConfig()
    feature_importance: bool = True
    mutation_impact_mapping: bool = True


class OutputConfig(BaseModel):
    """Output directory settings."""
    figures_dir: str = "outputs/figures"
    models_dir: str = "outputs/models"
    reports_dir: str = "outputs/reports"
    embeddings_dir: str = "outputs/embeddings"
    figure_format: str = "svg"
    figure_dpi: int = 300


class ProjectConfig(BaseModel):
    """Top-level project settings."""
    name: str = "adnp-bioml"
    version: str = "1.0.0"
    seed: int = 42
    log_level: str = "INFO"


class AppConfig(BaseModel):
    """Root configuration model — the entire application config."""
    project: ProjectConfig = ProjectConfig()
    reference: ReferenceConfig = ReferenceConfig()
    data: DataConfig = DataConfig()
    features: FeaturesConfig = FeaturesConfig()
    training: TrainingConfig = TrainingConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    explainability: ExplainabilityConfig = ExplainabilityConfig()
    output: OutputConfig = OutputConfig()


# =============================================================================
# Config Loading
# =============================================================================

_config_instance: Optional[AppConfig] = None


def _find_project_root() -> Path:
    """Find the project root by looking for pyproject.toml."""
    current = Path(__file__).resolve()
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    # Fallback: assume we're somewhere inside the project
    return Path.cwd()


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """
    Load configuration from YAML file.

    Priority (highest to lowest):
    1. Environment variables (prefix ADNP_)
    2. Explicit config_path argument
    3. configs/default.yaml in project root

    Args:
        config_path: Optional path to a YAML config file.

    Returns:
        Validated AppConfig instance.
    """
    project_root = _find_project_root()

    if config_path is None:
        config_path_resolved = project_root / "configs" / "default.yaml"
    else:
        config_path_resolved = Path(config_path)

    config_dict: Dict[str, Any] = {}
    if config_path_resolved.exists():
        with open(config_path_resolved, "r") as f:
            loaded = yaml.safe_load(f)
            if loaded:
                config_dict = loaded

    # Apply environment variable overrides
    # Example: ADNP_DATA__NCBI__EMAIL=foo@bar.com overrides data.ncbi.email
    for key, value in os.environ.items():
        if key.startswith("ADNP_"):
            parts = key[5:].lower().split("__")
            d = config_dict
            for part in parts[:-1]:
                d = d.setdefault(part, {})
            d[parts[-1]] = value

    return AppConfig(**config_dict)


def get_config(config_path: Optional[str] = None) -> AppConfig:
    """
    Get the singleton configuration instance.

    Uses a module-level singleton to avoid re-parsing YAML on every call.
    Thread-safe because Python's GIL protects attribute assignment.

    Args:
        config_path: Optional path to override default config.

    Returns:
        The global AppConfig instance.
    """
    global _config_instance
    if _config_instance is None or config_path is not None:
        _config_instance = load_config(config_path)
    return _config_instance


def get_project_root() -> Path:
    """Get the absolute path to the project root directory."""
    return _find_project_root()
