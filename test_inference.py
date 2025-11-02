#!/usr/bin/env python3
"""
Test script for the inference pipeline.
This script generates sample data and tests the inference functionality.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from homework4.config import load_config
from homework4.data_generation import generate_dataset
from homework4.pipeline import run_pipeline
from homework4.inference import process_new_data_file, monitor_and_process


def generate_test_data():
    """Generate test data for inference."""
    print("Generating test data...")
    
    # Load configuration
    config = load_config()
    
    # Generate a small dataset for testing
    x, y = generate_dataset(config.data, config.dvc.raw_data_dir)
    
    # Create a smaller test dataset for inference (10 samples)
    test_size = min(10, len(x))
    test_indices = np.random.choice(len(x), test_size, replace=False)
    test_data = x[test_indices]
    
    # Create DataFrame and save to test location
    test_df = pd.DataFrame(test_data, columns=[f'feature_{i}' for i in range(test_data.shape[1])])
    
    # Create test data directory
    test_data_dir = Path("test_data")
    test_data_dir.mkdir(exist_ok=True)
    
    # Save test data
    test_file = test_data_dir / "test_inference_data.csv"
    test_df.to_csv(test_file, index=False)
    
    print(f"Test data saved to: {test_file}")
    print(f"Test data shape: {test_df.shape}")
    
    return str(test_file)


def test_training_pipeline():
    """Test the training pipeline to ensure we have a trained model."""
    print("\n" + "="*50)
    print("Testing Training Pipeline")
    print("="*50)
    
    try:
        config = load_config()
        metrics = run_pipeline(config)
        print(f"Training completed successfully!")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        return True
    except Exception as e:
        print(f"Training failed: {str(e)}")
        return False


def test_inference_pipeline(test_file):
    """Test the inference pipeline with generated test data."""
    print("\n" + "="*50)
    print("Testing Inference Pipeline")
    print("="*50)
    
    try:
        # Test direct inference
        print("Testing direct inference...")
        result_path = process_new_data_file(test_file, "test_inference_results")
        print(f"Direct inference completed. Results saved to: {result_path}")
        
        # Test monitor and process function
        print("\nTesting monitor and process function...")
        
        # Copy test file to the monitored location
        config = load_config()
        monitored_path = config.airflow.inference_input_path
        monitored_dir = os.path.dirname(monitored_path)
        os.makedirs(monitored_dir, exist_ok=True)
        
        # Copy the test file to monitored location
        import shutil
        shutil.copy2(test_file, monitored_path)
        print(f"Copied test file to: {monitored_path}")
        
        # Test monitoring function
        monitor_result = monitor_and_process(monitored_path, "test_inference_results")
        
        if monitor_result:
            print(f"Monitor inference completed. Results saved to: {monitor_result}")
        else:
            print("No file found for monitoring (this is expected if file was already processed)")
        
        return True
        
    except Exception as e:
        print(f"Inference test failed: {str(e)}")
        return False


def main():
    """Main test function."""
    print("Homework4 Inference Pipeline Test")
    print("="*50)
    
    # Step 1: Test training pipeline
    training_success = test_training_pipeline()
    
    if not training_success:
        print("Training pipeline failed. Cannot proceed with inference tests.")
        return False
    
    # Step 2: Generate test data
    test_file = generate_test_data()
    
    # Step 3: Test inference pipeline
    inference_success = test_inference_pipeline(test_file)
    
    # Summary
    print("\n" + "="*50)
    print("Test Summary")
    print("="*50)
    print(f"Training Pipeline: {'✓ PASSED' if training_success else '✗ FAILED'}")
    print(f"Inference Pipeline: {'✓ PASSED' if inference_success else '✗ FAILED'}")
    
    if training_success and inference_success:
        print("\n🎉 All tests passed! The homework4 pipeline is working correctly.")
        return True
    else:
        print("\n❌ Some tests failed. Please check the error messages above.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
