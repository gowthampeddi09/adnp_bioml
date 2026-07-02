#!/usr/bin/env python
"""
ADNP BioML Platform — Main Entry Point
=========================================
Command Line Interface for the complete end-to-end pipeline.

USAGE:
    python scripts/run_pipeline.py data     # Fetch and process data
    python scripts/run_pipeline.py features # Extract classical + ESM2 features
    python scripts/run_pipeline.py train    # Train and evaluate models
    python scripts/run_pipeline.py explain  # Generate explainability reports
    python scripts/run_pipeline.py full     # Run the entire pipeline
"""

import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, TextColumn

# Add project root to Python path so we can run this from anywhere
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.common.config import get_config
from src.common.logging import setup_logging, get_logger

# Initialize CLI app
app = typer.Typer(
    name="adnp-bioml",
    help="AI-Powered ADNP Mutation Analysis Platform",
    add_completion=False,
)
console = Console()
logger = get_logger(__name__)


def print_banner():
    """Print a beautiful startup banner."""
    banner = """
    [bold cyan]ADNP BioML Platform[/bold cyan]
    [dim]Research-Grade Bioinformatics & AI System[/dim]
    """
    console.print(Panel(banner, border_style="cyan"))


@app.callback()
def main(
    config: Annotated[Optional[str], typer.Option("--config", "-c", help="Path to config YAML")] = None,
    log_level: Annotated[str, typer.Option("--log-level", "-l", help="Logging level")] = "INFO",
):
    """Global configuration before running commands."""
    # The config singleton is initialized upon first access
    cfg = get_config(config)
    setup_logging(level=log_level, rich_output=True)
    print_banner()


@app.command("data")
def cmd_data():
    """Phase 1: Fetch and build the ML dataset from NCBI/ClinVar."""
    from src.data.ingestion.uniprot_client import UniProtClient
    from src.data.ingestion.clinvar_client import ClinVarClient
    from src.data.preprocessing.dataset_builder import build_ml_dataset, save_dataset
    
    cfg = get_config()
    
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        transient=False,
    ) as progress:
        # Step 1: Fetch Wildtype
        task = progress.add_task("Fetching wild-type ADNP from UniProt...", total=None)
        uniprot = UniProtClient()
        wt_seq_obj = uniprot.get_sequence(cfg.reference.uniprot_id)
        wt_seq = wt_seq_obj.sequence
        progress.update(task, description=f"Found ADNP Wildtype ({len(wt_seq)} aa) [OK]")
        
        # Step 2: Fetch Variants
        task = progress.add_task("Fetching variants from ClinVar...", total=None)
        clinvar = ClinVarClient()
        variants = clinvar.fetch_adnp_variants()
        progress.update(task, description=f"Found {len(variants)} variants in ClinVar [OK]")
        
        # Step 3: Build Dataset
        task = progress.add_task("Building ML dataset...", total=None)
        df = build_ml_dataset(wt_seq, variants, include_wildtype=True)
        
        save_path = save_dataset(df, cfg.data.processed_dir)
        progress.update(task, description=f"Dataset saved to {save_path} [OK]")


@app.command("features")
def cmd_features(
    dataset_path: Annotated[str, typer.Option(help="Path to dataset")] = "data/processed/adnp_dataset.csv",
):
    """Phase 2: Extract biological features and language model embeddings."""
    import pandas as pd
    import numpy as np
    from src.features.pipeline import extract_all_classical_features
    from src.features.embeddings.esm2_embedder import ESM2Embedder
    from src.visualization.eda import generate_full_eda
    
    cfg = get_config()
    df = pd.read_csv(dataset_path)
    
    with Progress(
        TextColumn("[progress.description]{task.description}"),
    ) as progress:
        # Classical Features
        task = progress.add_task("Extracting classical features...", total=None)
        classical_X, classical_names = extract_all_classical_features(df)
        
        # Save classical features
        pd.DataFrame(classical_X, columns=classical_names).to_csv(
            Path(cfg.data.processed_dir) / "classical_features.csv", index=False
        )
        progress.update(task, description=f"Classical features extracted ({classical_X.shape[1]} features) [OK]")
        
        # ESM-2 Embeddings
        task = progress.add_task("Extracting ESM-2 embeddings...", total=None)
        embedder = ESM2Embedder()
        sequences = df["sequence"].tolist()
        esm_X = embedder.embed_batch(sequences)
        esm_names = embedder.get_feature_names()
        
        # Combine
        combined_X = np.hstack([classical_X, esm_X])
        combined_names = classical_names + esm_names
        
        # Save combined features
        np.save(Path(cfg.data.processed_dir) / "features_X.npy", combined_X)
        pd.Series(combined_names).to_csv(Path(cfg.data.processed_dir) / "feature_names.csv", index=False)
        np.save(Path(cfg.data.processed_dir) / "labels_y.npy", df["label"].values)
        
        progress.update(task, description=f"Embeddings extracted ({esm_X.shape[1]} features) [OK]")
        
        # EDA
        task = progress.add_task("Generating EDA visualisations...", total=None)
        classical_df = pd.DataFrame(classical_X, columns=classical_names)
        generate_full_eda(df, classical_df, esm_X, cfg.output.figures_dir)
        progress.update(task, description="EDA complete [OK]")


@app.command("train")
def cmd_train(
    features_path: Annotated[str, typer.Option(help="Path to features")] = "data/processed/features_X.npy",
    labels_path: Annotated[str, typer.Option(help="Path to labels")] = "data/processed/labels_y.npy",
):
    """Phase 3: Train and benchmark ML models."""
    import numpy as np
    from src.models.trainer import benchmark_all_models, train_final_model
    
    cfg = get_config()
    X = np.load(features_path)
    y = np.load(labels_path)
    
    console.print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features.")
    
    # Run Benchmark
    benchmark_all_models(X, y, output_dir=cfg.output.reports_dir)
    
    # Train Final Model (XGBoost usually wins on tabular data)
    final_model_name = "xgboost"
    train_final_model(final_model_name, X, y, save_path=cfg.output.models_dir)


@app.command("explain")
def cmd_explain():
    """Phase 4: Generate explainability and genomic impact reports."""
    import pickle
    import numpy as np
    import pandas as pd
    from src.models.explainability import generate_explainability_report
    
    cfg = get_config()
    
    # Load data
    X = np.load(Path(cfg.data.processed_dir) / "features_X.npy")
    y = np.load(Path(cfg.data.processed_dir) / "labels_y.npy")
    feature_names = pd.read_csv(Path(cfg.data.processed_dir) / "feature_names.csv")["0"].tolist()
    
    # Load model
    model_path = Path(cfg.output.models_dir) / "xgboost_model.pkl"
    scaler_path = Path(cfg.output.models_dir) / "xgboost_scaler.pkl"
    
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
        
    X_scaled = scaler.transform(X)
    
    with Progress(TextColumn("[progress.description]{task.description}")) as p:
        task = p.add_task("Generating SHAP explanations...", total=None)
        
        generate_explainability_report(
            model=model,
            model_name="xgboost",
            X=X_scaled,
            y=y,
            feature_names=feature_names,
            output_dir=Path(cfg.output.reports_dir) / "explainability",
        )
        
        p.update(task, description="Explainability report complete [OK]")


@app.command("full")
def cmd_full():
    """Run the entire end-to-end platform."""
    console.print("[bold green]Starting Full Pipeline[/bold green]")
    cmd_data()
    cmd_features()
    cmd_train()
    cmd_explain()
    console.print("[bold green]Pipeline Complete![/bold green]")


if __name__ == "__main__":
    app()
