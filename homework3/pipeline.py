from pathlib import Path
from typing import Dict
import argparse
import sys

import logging
import joblib

from homework3.config import PipelineConfig, load_config
from homework3.data_generation import generate_dataset, split_dataset
from homework3.model_factory import create_model
from homework3.train import evaluate_model, train_model


logger = logging.getLogger("main")
logging.basicConfig(level=logging.INFO)


def run_pipeline(config: PipelineConfig) -> Dict[str, float]:
    """
    Run the complete ML pipeline.

    Args:
        config: Pipeline configuration

    Returns:
        Dictionary with evaluation metrics
    """
    logger.info("Starting ML pipeline")
    logger.info(f"Model type: {config.model.model_type.value}")

    # Generate dataset
    logger.info("Generating dataset...")
    x, y = generate_dataset(config.data, config.dvc.raw_data_dir)
    logger.info(f"Dataset shape: {x.shape}, Classes: {len(set(y))}")

    # Split dataset
    logger.info("Splitting dataset...")
    x_train, x_test, y_train, y_test = split_dataset(x, y, config.data, config.dvc.processed_data_dir)
    logger.info(f"Train size: {x_train.shape[0]}, Test size: {x_test.shape[0]}")

    # Create model
    logger.info("Creating model...")
    model = create_model(config.model)
    logger.info(f"Model created: {type(model).__name__}")

    # Train model
    logger.info("Training model...")
    model = train_model(model, x_train, y_train)
    logger.info("Model training completed")

    # Evaluate model
    logger.info("Evaluating model...")
    _, metrics = evaluate_model(model, x_test, y_test, config.dvc.metrics_dir)

    for metric_name, metric_value in metrics.items():
        logger.info(f"{metric_name}: {metric_value:.4f}")

    # Save model
    output_dir = Path(config.dvc.models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{config.model.model_type.value}_model.pkl"
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")

    return metrics


def prepare_data(config: PipelineConfig) -> None:
    """Prepare data stage for DVC pipeline."""
    logger.info("Starting data preparation stage")
    
    # Generate dataset
    x, y = generate_dataset(config.data, config.dvc.raw_data_dir)
    logger.info(f"Dataset generated: {x.shape}, Classes: {len(set(y))}")

    # Split dataset
    x_train, x_test, y_train, y_test = split_dataset(x, y, config.data, config.dvc.processed_data_dir)
    logger.info(f"Dataset split: Train={x_train.shape[0]}, Test={x_test.shape[0]}")


def train_model_stage(config: PipelineConfig) -> None:
    """Train model stage for DVC pipeline."""
    logger.info("Starting model training stage")
    
    # Load processed data
    import pandas as pd
    train_features = pd.read_csv(Path(config.dvc.processed_data_dir) / "train_features.csv")
    train_labels = pd.read_csv(Path(config.dvc.processed_data_dir) / "train_labels.csv")
    
    x_train = train_features.values
    y_train = train_labels.values.flatten()
    
    # Create and train model
    model = create_model(config.model)
    logger.info(f"Training model: {type(model).__name__}")
    
    model = train_model(model, x_train, y_train)
    logger.info("Model training completed")
    
    # Save model
    output_dir = Path(config.dvc.models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{config.model.model_type.value}_model.pkl"
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")


def evaluate_model_stage(config: PipelineConfig) -> None:
    """Evaluate model stage for DVC pipeline."""
    logger.info("Starting model evaluation stage")
    
    # Load test data
    import pandas as pd
    test_features = pd.read_csv(Path(config.dvc.processed_data_dir) / "test_features.csv")
    test_labels = pd.read_csv(Path(config.dvc.processed_data_dir) / "test_labels.csv")
    
    x_test = test_features.values
    y_test = test_labels.values.flatten()
    
    # Load model
    model_path = Path(config.dvc.models_dir) / f"{config.model.model_type.value}_model.pkl"
    model = joblib.load(model_path)
    
    # Evaluate model
    _, metrics = evaluate_model(model, x_test, y_test, config.dvc.metrics_dir)
    
    for metric_name, metric_value in metrics.items():
        logger.info(f"{metric_name}: {metric_value:.4f}")


def main():
    """Main entry point for the pipeline."""
    parser = argparse.ArgumentParser(description="ML Pipeline with DVC")
    parser.add_argument("stage", choices=["prepare", "train", "evaluate"], 
                       help="Pipeline stage to run", nargs='?', default=None)
    parser.add_argument("--params", default="params.yaml", 
                       help="Parameters file path")
    
    args = parser.parse_args()
    
    config = load_config(args.params)
    
    if args.stage == "prepare":
        prepare_data(config)
    elif args.stage == "train":
        train_model_stage(config)
    elif args.stage == "evaluate":
        evaluate_model_stage(config)
    else:
        # Run full pipeline if no stage specified
        metrics = run_pipeline(config)
        logger.info(f"Pipeline completed successfully. Accuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    logger.warning("hello")
    main()
