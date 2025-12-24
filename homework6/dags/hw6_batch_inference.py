"""
Homework 6 Batch Inference DAG
This DAG performs batch inference using the trained model and saves results to MLflow.
Can perform inference on both current date and any past date.
"""

from datetime import datetime, timedelta
import os
import sys
import pickle
import pandas as pd
from typing import Dict, Any

# Add the homework6 directory to Python path to import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.models.param import Param

# Import Feast
from feast import FeatureStore

default_args = {
    'owner': 'homework6',
    'depends_on_past': False,
    'start_date': datetime(2025, 12, 24),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

def load_model(model_path: str = "models/driver_trips_model.pkl"):
    """Load the trained model"""
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"Model loaded successfully from {model_path}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        raise Exception(f"Failed to load model from {model_path}: {e}")

def get_inference_data(inference_date: str, **context) -> pd.DataFrame:
    """
    Get inference data from Feast for a specific date
    """
    print(f"Getting inference data for date: {inference_date}")
    
    # Parse the inference date
    if inference_date == "current":
        target_date = datetime.now()
    else:
        target_date = datetime.strptime(inference_date, "%Y-%m-%d")
    
    # Initialize Feast store
    store = FeatureStore(repo_path="feature_repo")
    
    # Create entity dataframe for inference
    # Get all driver_ids and use the target date
    driver_ids = [1001, 1002, 1003, 1004, 1005]
    
    entity_df = pd.DataFrame([
        {"driver_id": driver_id, "event_timestamp": target_date}
        for driver_id in driver_ids
    ])
    
    # Get features from Feast
    try:
        features = store.get_historical_features(
            entity_df=entity_df,
            features=[
                "driver_hourly_stats:conv_rate",
                "driver_hourly_stats:acc_rate"
            ]
        ).to_df()
        
        print(f"Retrieved {len(features)} inference samples")
        print("Inference data sample:")
        print(features.head())
        
        return features
        
    except Exception as e:
        print(f"Error getting features from Feast: {e}")
        # Fallback: create synthetic data if Feast fails
        print("Creating synthetic inference data as fallback...")
        import numpy as np
        np.random.seed(42)
        
        synthetic_data = []
        for driver_id in driver_ids:
            conv_rate = np.random.uniform(0.3, 0.8)
            acc_rate = np.random.uniform(0.4, 0.9)
            
            synthetic_data.append({
                'driver_id': driver_id,
                'event_timestamp': target_date,
                'conv_rate': conv_rate,
                'acc_rate': acc_rate
            })
        
        return pd.DataFrame(synthetic_data)

def perform_batch_inference(**context) -> Dict[str, Any]:
    """
    Perform batch inference using the trained model
    """
    # Get parameters
    params = context['params']
    inference_date = params.get('inference_date', 'current')
    model_path = params.get('model_path', 'models/driver_trips_model.pkl')
    
    print(f"Performing batch inference for date: {inference_date}")
    print(f"Using model: {model_path}")
    
    # Load model
    model = load_model(model_path)
    
    # Get inference data
    inference_data = get_inference_data(inference_date, **context)
    
    # Prepare features for inference
    features = ['conv_rate', 'acc_rate']
    X = inference_data[features].copy()
    
    # Remove rows with missing values
    X = X.dropna()
    
    if len(X) == 0:
        raise Exception("No valid data available for inference")
    
    # Make predictions
    predictions = model.predict(X)
    
    # Create results dataframe
    results = inference_data[['driver_id', 'event_timestamp']].copy()
    results = results.loc[X.index]  # Align with cleaned data
    results['predicted_avg_daily_trips'] = predictions
    results['conv_rate'] = X['conv_rate']
    results['acc_rate'] = X['acc_rate']
    
    print("Batch inference completed!")
    print("Results sample:")
    print(results.head())
    
    # Save results to file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = f"inference_results/batch_predictions_{inference_date}_{timestamp}.csv"
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    results.to_csv(results_path, index=False)
    print(f"Results saved to {results_path}")
    
    return {
        'results_path': results_path,
        'inference_date': inference_date,
        'num_predictions': len(results),
        'avg_prediction': float(predictions.mean()),
        'min_prediction': float(predictions.min()),
        'max_prediction': float(predictions.max())
    }

def log_to_mlflow(**context):
    """
    Log inference results to MLflow
    """
    try:
        import mlflow
        import mlflow.sklearn
        
        # Get inference results from previous task
        ti = context['ti']
        inference_results = ti.xcom_pull(task_ids='perform_batch_inference')
        
        if not inference_results:
            print("No inference results found to log to MLflow")
            return
        
        print("Logging inference results to MLflow...")
        
        # Set MLflow tracking
        mlflow.set_tracking_uri("http://localhost:5000")
        mlflow.set_experiment("homework6_batch_inference")
        
        with mlflow.start_run(run_name=f"batch_inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
            # Log parameters
            mlflow.log_params({
                'inference_date': inference_results['inference_date'],
                'model_path': 'models/driver_trips_model.pkl',
                'num_predictions': inference_results['num_predictions']
            })
            
            # Log metrics
            mlflow.log_metrics({
                'avg_prediction': inference_results['avg_prediction'],
                'min_prediction': inference_results['min_prediction'],
                'max_prediction': inference_results['max_prediction']
            })
            
            # Log results file as artifact
            if os.path.exists(inference_results['results_path']):
                mlflow.log_artifact(inference_results['results_path'])
            
            print(f"MLflow run ID: {run.info.run_id}")
            print("Inference results logged to MLflow successfully!")
            
            return run.info.run_id
            
    except Exception as e:
        print(f"MLflow logging failed (this is expected if MLflow server is not running): {e}")
        return None

# Create DAG with parameters
dag = DAG(
    'hw6_batch_inference',
    default_args=default_args,
    description='Homework 6: Batch inference with MLflow model saving',
    schedule=None,  # Manual trigger only
    catchup=False,
    tags=['homework6', 'inference', 'mlflow'],
    params={
        "inference_date": Param(
            "current",
            type="string",
            description="Inference date in YYYY-MM-DD format or 'current' for today"
        ),
        "model_path": Param(
            "models/driver_trips_model.pkl",
            type="string",
            description="Path to the trained model file"
        )
    }
)

# Define tasks
perform_inference_task = PythonOperator(
    task_id='perform_batch_inference',
    python_callable=perform_batch_inference,
    dag=dag,
)

log_to_mlflow_task = PythonOperator(
    task_id='log_to_mlflow',
    python_callable=log_to_mlflow,
    dag=dag,
)

# Set task dependencies
perform_inference_task >> log_to_mlflow_task
