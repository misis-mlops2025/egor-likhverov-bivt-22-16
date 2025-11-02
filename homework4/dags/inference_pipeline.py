"""
Airflow DAG for batch inference pipeline.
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
from airflow.sensors.filesystem import FileSensor
from airflow.operators.bash import BashOperator

from homework4.config import load_config
from homework4.inference import monitor_and_process


default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 3,
    'retry_delay': timedelta(minutes=2),
}

def wait_for_new_data(**context):
    """Wait for new data file to appear."""
    # This function is mainly for logging - the actual waiting is done by FileSensor
    return "Waiting for new data file..."

def process_inference_task(**context):
    """Process new data file for inference."""
    config = load_config()
    input_file_path = config.airflow.inference_input_path
    output_dir = config.airflow.inference_output_dir
    
    try:
        result_path = monitor_and_process(input_file_path, output_dir)
        if result_path:
            return f"Inference completed. Results saved to: {result_path}"
        else:
            return "No new data file found to process"
    except Exception as e:
        error_msg = f"Error processing inference: {str(e)}"
        raise Exception(error_msg)

def cleanup_task(**context):
    """Cleanup task that runs after inference."""
    # This task can be used for any additional cleanup needed
    return "Cleanup completed"

with DAG(
    dag_id='batch_inference_pipeline',
    default_args=default_args,
    description='Batch Inference Pipeline for Real-time Data Processing',
    schedule_interval='@continuous',  # Run continuously
    catchup=False,
    tags=['ml', 'inference', 'batch', 'homework4'],
    max_active_runs=1,  # Only one run at a time
) as dag:
    
    # Task 1: Wait for new data file
    config = load_config()
    wait_for_data = FileSensor(
        task_id='wait_for_new_data',
        filepath=config.airflow.inference_input_path,
        fs_conn_id='fs_default',
        poke_interval=config.airflow.inference_poke_interval,  # Check every 30 seconds
        timeout=config.airflow.inference_timeout,  # Timeout after 24 hours
        mode='reschedule',  # Free up worker while waiting
        soft_fail=False,
        doc_md="""
        ### File Sensor Task
        
        This task monitors for the appearance of new data files.
        
        - **File Path**: {filepath}
        - **Check Interval**: {poke_interval} seconds
        - **Timeout**: {timeout} seconds
        - **Mode**: reschedule (frees up worker while waiting)
        
        The sensor will continuously check if the file exists and will proceed
        to the next task once the file is detected.
        """.format(
            filepath=config.airflow.inference_input_path,
            poke_interval=config.airflow.inference_poke_interval,
            timeout=config.airflow.inference_timeout
        )
    )
    
    # Task 2: Process inference
    process_inference = PythonOperator(
        task_id='process_inference',
        python_callable=process_inference_task,
        doc_md="""
        ### Inference Processing Task
        
        This task handles:
        - Loading the trained model
        - Reading the new data file
        - Making predictions on the data
        - Saving predictions to the inference_results directory
        - Deleting the input file after successful processing
        
        The task uses the `monitor_and_process` function from the homework4 inference module.
        """
    )
    
    # Task 3: Cleanup
    cleanup = PythonOperator(
        task_id='cleanup',
        python_callable=cleanup_task,
        doc_md="""
        ### Cleanup Task
        
        This task performs any additional cleanup needed after inference processing.
        Currently, it's a placeholder that can be extended with:
        - Log rotation
        - Temporary file cleanup
        - Notification sending
        - Resource monitoring
        """
    )
    
    # Define task dependencies
    wait_for_data >> process_inference >> cleanup
