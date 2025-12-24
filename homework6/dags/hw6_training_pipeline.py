"""
Homework 6 Training Pipeline DAG
This DAG pulls features from Feast and trains a model to predict avg_daily_trips
using conv_rate and acc_rate features.
"""

from datetime import datetime, timedelta
import os
import sys

# Add the homework6 directory to Python path to import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

# Import our training module
from train_model import ModelTrainer

default_args = {
    'owner': 'homework6',
    'depends_on_past': False,
    'start_date': datetime(2025, 12, 24),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

def pull_features_and_train_model(**context):
    """
    Pull features from Feast and train the model
    """
    print("Starting feature pulling and model training...")
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Get training data from Feast
    training_data = trainer.get_training_data()
    
    # Prepare data
    X, y, features, target = trainer.prepare_data(training_data)
    
    # Train model
    X_train, X_test, y_train, y_test = trainer.train_model(X, y)
    
    # Save model locally
    model_path = trainer.save_model()
    
    # Try to log to MLflow (optional)
    try:
        run_id = trainer.log_to_mlflow(X_train, X_test, y_train, y_test)
        print(f"Model logged to MLflow with run ID: {run_id}")
    except Exception as e:
        print(f"MLflow logging failed (this is expected if MLflow server is not running): {e}")
    
    print("Training completed successfully!")
    return {
        'model_path': model_path,
        'features': features,
        'target': target,
        'metrics': trainer.metrics
    }

def materialize_features(**context):
    """
    Materialize features in Feast online store
    """
    print("Materializing features in Feast...")
    
    # Change to feature repo directory and materialize
    os.chdir('/home/egorl/egor-likhverov-bivt-22-16/homework6/feature_repo')
    
    # Materialize features for the last 10 days
    end_date = datetime.now()
    start_date = end_date - timedelta(days=10)
    
    import subprocess
    result = subprocess.run([
        'feast', 'materialize', 
        start_date.strftime('%Y-%m-%dT%H:%M:%S'), 
        end_date.strftime('%Y-%m-%dT%H:%M:%S')
    ], capture_output=True, text=True)
    
    if result.returncode == 0:
        print("Features materialized successfully!")
        print(result.stdout)
    else:
        print(f"Error materializing features: {result.stderr}")
        raise Exception(f"Feature materialization failed: {result.stderr}")

# Create DAG
dag = DAG(
    'hw6_training_pipeline',
    default_args=default_args,
    description='Homework 6: Pull features from Feast and train model',
    schedule_interval=timedelta(days=1),
    catchup=False,
    tags=['homework6', 'feast', 'ml'],
)

# Define tasks
materialize_task = PythonOperator(
    task_id='materialize_features',
    python_callable=materialize_features,
    dag=dag,
)

train_model_task = PythonOperator(
    task_id='train_model',
    python_callable=pull_features_and_train_model,
    dag=dag,
)

# Set task dependencies
materialize_task >> train_model_task
