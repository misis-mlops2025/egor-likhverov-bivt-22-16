"""
MLFlow configuration for experiment tracking and model registry.

This module provides configuration and utilities for MLFlow integration
with AWS S3 storage and the MLFlow tracking server.
"""

import os
from pathlib import Path
from typing import Optional

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient


class MLFlowConfig:
    """Configuration class for MLFlow settings."""

    def __init__(self):
        # MLFlow server configuration
        self.tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://89.169.171.107:8000")

        # AWS S3 configuration
        self.s3_endpoint_url = os.getenv(
            "MLFLOW_S3_ENDPOINT_URL", "https://storage.yandexcloud.net"
        )

        # AWS credentials (from environment or Docker secrets)
        self.aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID", "YCAJE7EasWFd2LIH_j9tbt1Ar")

        self.aws_secret_access_key = os.getenv(
            "AWS_SECRET_ACCESS_KEY", "YCP5frOh73GPSCHB8_1OhKw7Nk259ak4wlLSFhoF"
        )

        # S3 bucket configuration
        self.bucket_name = "mlops-storage-misis"
        self.experiment_prefix = "likhverov_egor"  # Using surname_name format

        # Local artifact directory
        self.local_artifact_root = Path("./mlartifacts")

        # Experiment name
        self.experiment_name = f"{self.experiment_prefix}_homework5"

    def setup_mlflow(self):
        """Configure MLFlow with the specified settings."""
        # Set tracking URI
        mlflow.set_tracking_uri(self.tracking_uri)

        # Configure S3 as artifact repository
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = self.s3_endpoint_url
        os.environ["AWS_ACCESS_KEY_ID"] = self.aws_access_key_id
        os.environ["AWS_SECRET_ACCESS_KEY"] = self.aws_secret_access_key

        # Create S3 artifact path
        s3_artifact_path = f"s3://{self.bucket_name}/{self.experiment_prefix}"

        # Set experiment
        mlflow.set_experiment(self.experiment_name)

        return s3_artifact_path

    def get_client(self) -> MlflowClient:
        """Get MLFlow client instance."""
        return MlflowClient(tracking_uri=self.tracking_uri)

    def log_model(self, model, model_name: str, artifact_path: Optional[str] = None):
        """Log a model to MLFlow."""
        with mlflow.start_run() as run:
            # Log model
            mlflow.sklearn.log_model(model, model_name, artifact_path=artifact_path)

            # Log additional metadata
            mlflow.log_params(
                {
                    "model_type": type(model).__name__,
                    "experiment_name": self.experiment_name,
                    "s3_bucket": self.bucket_name,
                    "s3_prefix": self.experiment_prefix,
                }
            )

            return run.info.run_id

    def log_metrics(self, metrics: dict, step: Optional[int] = None):
        """Log metrics to MLFlow."""
        mlflow.log_metrics(metrics, step=step)

    def log_parameters(self, params: dict):
        """Log parameters to MLFlow."""
        mlflow.log_params(params)

    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None):
        """Log a local file or directory to MLFlow."""
        mlflow.log_artifact(local_path, artifact_path=artifact_path)

    def create_experiment(self, experiment_name: Optional[str] = None):
        """Create a new experiment."""
        exp_name = experiment_name or self.experiment_name
        client = self.get_client()

        try:
            experiment_id = client.create_experiment(exp_name)
            print(f"Created experiment '{exp_name}' with ID: {experiment_id}")
            return experiment_id
        except Exception as e:
            print(f"Experiment might already exist: {e}")
            # Try to get existing experiment
            experiment = client.get_experiment_by_name(exp_name)
            if experiment:
                return experiment.experiment_id
            raise

    def list_experiments(self):
        """List all experiments."""
        client = self.get_client()
        experiments = client.list_experiments()

        print("Available experiments:")
        for exp in experiments:
            print(f"  - {exp.name} (ID: {exp.experiment_id})")

        return experiments

    def get_experiment_runs(self, experiment_name: Optional[str] = None):
        """Get runs for a specific experiment."""
        exp_name = experiment_name or self.experiment_name
        client = self.get_client()

        experiment = client.get_experiment_by_name(exp_name)
        if not experiment:
            print(f"Experiment '{exp_name}' not found")
            return []

        runs = client.search_runs(experiment_ids=[experiment.experiment_id])
        return runs


def setup_mlflow_for_pipeline():
    """Convenience function to setup MLFlow for the ML pipeline."""
    config = MLFlowConfig()
    artifact_path = config.setup_mlflow()

    print(f"MLFlow configured with:")
    print(f"  Tracking URI: {config.tracking_uri}")
    print(f"  S3 Endpoint: {config.s3_endpoint_url}")
    print(f"  Bucket: {config.bucket_name}")
    print(f"  Experiment: {config.experiment_name}")
    print(f"  Artifact Path: {artifact_path}")

    return config


if __name__ == "__main__":
    # Test MLFlow configuration
    config = setup_mlflow_for_pipeline()

    # List experiments
    config.list_experiments()

    # Create experiment if it doesn't exist
    config.create_experiment()

    print("MLFlow configuration completed successfully!")
