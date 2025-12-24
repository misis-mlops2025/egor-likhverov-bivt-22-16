import logging
import os
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional
import joblib
from datetime import datetime

from homework4.config import PipelineConfig, load_config

logger = logging.getLogger(__name__)


class ModelInference:
    """Class for handling model inference operations."""
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """Initialize the inference handler.
        
        Args:
            config: Pipeline configuration. If None, loads from default params.yaml
        """
        self.config = config or load_config()
        self.model = None
        self.model_path = None
        
    def load_model(self, model_path: Optional[str] = None) -> None:
        """Load the trained model.
        
        Args:
            model_path: Path to the model file. If None, uses default from config
        """
        if model_path is None:
            model_path = Path(self.config.dvc.models_dir) / f"{self.config.model.model_type.value}_model.pkl"
        
        self.model_path = Path(model_path)
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")
            
        self.model = joblib.load(self.model_path)
        logger.info(f"Model loaded from {self.model_path}")
        
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Make predictions on the input data.
        
        Args:
            data: Input data for prediction
            
        Returns:
            DataFrame with predictions
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
            
        predictions = self.model.predict(data)
        probabilities = None
        
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(data)
            
        result_df = pd.DataFrame({
            'prediction': predictions,
            'timestamp': datetime.now().isoformat()
        })
        
        if probabilities is not None:
            for i, prob in enumerate(probabilities.T):
                result_df[f'probability_class_{i}'] = prob
                
        logger.info(f"Generated predictions for {len(data)} samples")
        return result_df
        
    def predict_from_csv(self, csv_path: str) -> pd.DataFrame:
        """Load data from CSV and make predictions.
        
        Args:
            csv_path: Path to the CSV file with input data
            
        Returns:
            DataFrame with predictions
        """
        logger.info(f"Loading data from {csv_path}")
        data = pd.read_csv(csv_path)
        return self.predict(data)
        
    def save_predictions(self, predictions: pd.DataFrame, output_path: str) -> None:
        """Save predictions to a file.
        
        Args:
            predictions: DataFrame with predictions
            output_path: Path to save the predictions
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        predictions.to_csv(output_path, index=False)
        logger.info(f"Predictions saved to {output_path}")


def process_new_data_file(input_file: str, output_dir: str = "inference_results") -> str:
    """Process a new data file and save predictions.
    
    Args:
        input_file: Path to the input CSV file
        output_dir: Directory to save predictions
        
    Returns:
        Path to the saved predictions file
    """
    config = load_config()
    inference = ModelInference(config)
    
    # Load model
    inference.load_model()
    
    # Make predictions
    predictions = inference.predict_from_csv(input_file)
    
    # Generate output filename
    input_path = Path(input_file)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"predictions_{timestamp}_{input_path.stem}.csv"
    output_path = Path(output_dir) / output_filename
    
    # Save predictions
    inference.save_predictions(predictions, output_path)
    
    return str(output_path)


def monitor_and_process(input_file_path: str = "/opt/data/new_data.csv", 
                       output_dir: str = "inference_results") -> Optional[str]:
    """Monitor for new data file and process it if exists.
    
    Args:
        input_file_path: Path to monitor for new data file
        output_dir: Directory to save predictions
        
    Returns:
        Path to processed predictions file, or None if no file found
    """
    if not os.path.exists(input_file_path):
        logger.info(f"No new data file found at {input_file_path}")
        return None
        
    try:
        logger.info(f"Processing new data file: {input_file_path}")
        result_path = process_new_data_file(input_file_path, output_dir)
        
        # Delete the input file after processing
        os.remove(input_file_path)
        logger.info(f"Processed and deleted input file: {input_file_path}")
        
        return result_path
        
    except Exception as e:
        logger.error(f"Error processing file {input_file_path}: {str(e)}")
        # Don't delete the file if processing failed
        raise


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Model inference")
    parser.add_argument("--input", required=True, help="Input CSV file path")
    parser.add_argument("--output", default="inference_results", help="Output directory")
    parser.add_argument("--params", default="params.yaml", help="Parameters file path")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    try:
        result_path = process_new_data_file(args.input, args.output)
        print(f"Predictions saved to: {result_path}")
    except Exception as e:
        print(f"Error: {str(e)}")
        exit(1)
