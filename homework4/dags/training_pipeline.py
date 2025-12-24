"""
Airflow DAG for ML training pipeline.
"""
from datetime import datetime, timedelta
from pathlib import Path
import sys
import os

# Add the project root to Python path to import homework4 modules
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.operators.bash import BashOperator

from homework4.config import load_config
from homework4.pipeline import prepare_data, train_model_stage, evaluate_model_stage


default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

def prepare_data_task(**context):
    """Task for data preparation."""
    config = load_config()
    prepare_data(config)
    return "Data preparation completed"

def train_model_task(**context):
    """Task for model training."""
    config = load_config()
    train_model_stage(config)
    return "Model training completed"

def evaluate_model_task(**context):
    """Task for model evaluation."""
    config = load_config()
    evaluate_model_stage(config)
    return "Model evaluation completed"

with DAG(
    dag_id='ml_training_pipeline',
    default_args=default_args,
    description='ML Training Pipeline with Data Generation, Training, and Evaluation',
    schedule_interval='@daily',
    catchup=False,
    tags=['ml', 'training', 'homework4'],
) as dag:
    
    # Task 1: Data Generation and Preprocessing
    data_preparation = PythonOperator(
        task_id='data_preparation',
        python_callable=prepare_data_task,
        doc_md="""
        ### Data Preparation Task
        
        This task handles:
        - Data generation using the configured parameters
        - Data splitting into train/test sets
        - Saving processed data to the configured directories
        
        The task uses the existing `prepare_data` function from the homework4 pipeline.
        """
    )
    
    # Task 2: Model Training
    model_training = PythonOperator(
        task_id='model_training',
        python_callable=train_model_task,
        doc_md="""
        ### Model Training Task
        
        This task handles:
        - Loading the processed training data
        - Creating and training the model based on configuration
        - Saving the trained model to the models directory
        
        The task uses the existing `train_model_stage` function from the homework4 pipeline.
        """
    )
    
    # Task 3: Model Evaluation
    model_evaluation = PythonOperator(
        task_id='model_evaluation',
        python_callable=evaluate_model_task,
        doc_md="""
        ### Model Evaluation Task
        
        This task handles:
        - Loading the trained model and test data
        - Evaluating the model performance
        - Saving evaluation metrics to the metrics directory
        
        The task uses the existing `evaluate_model_stage` function from the homework4 pipeline.
        """
    )
    
    # Define task dependencies
    data_preparation >> model_training >> model_evaluation
