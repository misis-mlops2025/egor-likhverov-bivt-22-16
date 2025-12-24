# Homework 4: ML Pipeline with Airflow Orchestration

This homework implements a complete machine learning pipeline with Airflow orchestration, including both training and batch inference capabilities.

## Overview

Homework 4 extends the existing ML pipeline from homework3 with the following features:

1. **Training Pipeline with Airflow DAG**: Automated data generation, preprocessing, model training, and evaluation
2. **Batch Inference Pipeline**: Real-time monitoring for new data files and automated prediction processing
3. **Airflow Integration**: Complete orchestration using Apache Airflow
4. **Configuration Management**: Extended configuration system to support Airflow settings

## Project Structure

```
homework4/
├── __init__.py
├── config.py              # Extended configuration with Airflow settings
├── data_generation.py     # Data generation functionality
├── inference.py           # NEW: Inference module for batch processing
├── model_factory.py       # Model creation utilities
├── pipeline.py            # Updated pipeline with homework4 imports
├── train.py              # Model training functionality
└── dags/                 # NEW: Airflow DAGs
    ├── __init__.py
    ├── training_pipeline.py      # Training pipeline DAG
    └── inference_pipeline.py     # Batch inference DAG

setup_airflow.sh          # Airflow setup script
test_inference.py         # Test script for the complete pipeline
params.yaml              # Updated configuration with Airflow settings
pyproject.toml           # Updated dependencies (includes Airflow)
```

## Features

### 1. Training Pipeline (`ml_training_pipeline` DAG)

The training pipeline consists of three main tasks:

- **Data Preparation**: Generates synthetic data and splits it into train/test sets
- **Model Training**: Trains the configured model (Logistic Regression, Random Forest, or Decision Tree)
- **Model Evaluation**: Evaluates the trained model and saves metrics

**Schedule**: Daily (`@daily`)
**Dependencies**: `data_preparation >> model_training >> model_evaluation`

### 2. Batch Inference Pipeline (`batch_inference_pipeline` DAG)

The inference pipeline monitors for new data files and processes them automatically:

- **File Sensor**: Monitors `/opt/data/new_data.csv` for new data files
- **Inference Processing**: Loads the trained model, makes predictions, and saves results
- **Cleanup**: Performs post-processing cleanup tasks

**Schedule**: Continuous monitoring
**File Check Interval**: 30 seconds
**Timeout**: 24 hours
**Dependencies**: `wait_for_data >> process_inference >> cleanup`

### 3. Inference Module

The `inference.py` module provides:

- `ModelInference` class for loading models and making predictions
- `process_new_data_file()` function for processing individual files
- `monitor_and_process()` function for the file monitoring workflow
- Automatic file cleanup after successful processing

## Installation and Setup

### Prerequisites

- Python 3.10+
- Apache Airflow
- Required Python packages (see `pyproject.toml`)

### Step 1: Install Dependencies

```bash
# Install project dependencies
make requirements

# Or using uv directly
uv sync
```

### Step 2: Set Up Airflow

```bash
# Run the Airflow setup script
./setup_airflow.sh
```

The setup script will:
- Create necessary Airflow directories
- Copy DAGs to the Airflow folder
- Create Airflow configuration
- Initialize the Airflow database
- Create an admin user

### Step 3: Start Airflow

```bash
# Set Airflow home
export AIRFLOW_HOME=$(pwd)/airflow

# Start the Airflow scheduler (in one terminal)
airflow scheduler

# Start the Airflow webserver (in another terminal)
airflow webserver --port 8080
```

Access the Airflow UI at: http://localhost:8080
- Username: `admin`
- Password: `admin`

### Step 4: Create Required Directories

```bash
# Create directories for data monitoring and results
sudo mkdir -p /opt/data
sudo chmod 755 /opt/data
mkdir -p inference_results
```

## Usage

### Running the Training Pipeline

1. **Manual Training**:
   ```bash
   python -m homework4.pipeline
   ```

2. **Via Airflow**:
   - Enable the `ml_training_pipeline` DAG in Airflow UI
   - Trigger it manually or wait for the daily schedule

3. **Via DVC**:
   ```bash
   dvc repro
   ```

### Running Batch Inference

1. **Manual Inference**:
   ```bash
   python -m homework4.inference --input /path/to/data.csv --output results/
   ```

2. **Automated via Airflow**:
   - Enable the `batch_inference_pipeline` DAG in Airflow UI
   - Place new data files at `/opt/data/new_data.csv`
   - The pipeline will automatically detect and process them

3. **File Monitoring**:
   ```python
   from homework4.inference import monitor_and_process
   
   # Monitor and process if file exists
   result = monitor_and_process("/opt/data/new_data.csv", "results/")
   ```

### Testing the Complete Pipeline

```bash
# Run the comprehensive test script
./test_inference.py
```

The test script will:
1. Run the training pipeline to create a trained model
2. Generate test data for inference
3. Test both direct inference and file monitoring functionality

## Configuration

The pipeline is configured through `params.yaml`:

```yaml
# Existing configuration sections...
data: {...}
model: {...}
dvc: {...}

# NEW: Airflow configuration
airflow:
  dags_folder: homework4/dags
  inference_input_path: /opt/data/new_data.csv
  inference_output_dir: inference_results
  training_schedule: "@daily"
  inference_poke_interval: 30
  inference_timeout: 86400
  max_active_inference_runs: 1
```

## How It Works

### Training Pipeline Flow

1. **Data Generation**: Creates synthetic classification data using configured parameters
2. **Data Splitting**: Splits data into training and testing sets
3. **Model Training**: Trains the specified model type with configured hyperparameters
4. **Model Evaluation**: Evaluates performance and saves metrics to `metrics/metrics.json`
5. **Model Persistence**: Saves the trained model to `models/{model_type}_model.pkl`

### Inference Pipeline Flow

1. **File Monitoring**: Continuously monitors `/opt/data/new_data.csv`
2. **Model Loading**: Loads the latest trained model from `models/` directory
3. **Data Processing**: Reads the new data file and makes predictions
4. **Result Saving**: Saves predictions with timestamps to `inference_results/`
5. **File Cleanup**: Deletes the processed input file

### Airflow Integration

- **Training DAG**: Runs daily, handles the complete ML training workflow
- **Inference DAG**: Runs continuously, monitors for new data files
- **Error Handling**: Configurable retries and error notifications
- **Resource Management**: Proper task scheduling and resource allocation

## File Formats

### Input Data Format

The inference pipeline expects CSV files with the same feature structure as the training data:

```csv
feature_0,feature_1,feature_2,...,feature_n
1.23,2.45,0.67,...,3.21
4.56,1.23,2.89,...,0.45
...
```

### Output Prediction Format

The pipeline saves predictions in the following format:

```csv
prediction,timestamp,probability_class_0,probability_class_1
1,2024-01-01T12:00:00,0.15,0.85
0,2024-01-01T12:00:01,0.92,0.08
...
```

## Monitoring and Logging

- **Airflow UI**: Monitor DAG runs, task status, and execution logs
- **File System**: Check `inference_results/` for prediction outputs
- **Logs**: Airflow logs are stored in `airflow/logs/`
- **Metrics**: Training metrics are saved in `metrics/metrics.json`

## Troubleshooting

### Common Issues

1. **Permission Errors**:
   ```bash
   sudo chmod 755 /opt/data
   sudo chown $USER:$USER /opt/data
   ```

2. **Model Not Found**:
   - Ensure the training pipeline has run successfully
   - Check that the model file exists in `models/` directory

3. **Airflow Connection Issues**:
   - Verify Airflow is running: `airflow dags list`
   - Check Airflow logs for detailed error messages

4. **Import Errors**:
   - Ensure all dependencies are installed: `uv sync`
   - Check Python path includes the project root

### Debug Mode

Enable debug logging by setting:

```bash
export AIRFLOW__LOGGING__LEVEL=DEBUG
```

## Extensions

The pipeline is designed to be easily extensible:

- **New Models**: Add model types to `ModelType` enum and `ModelFactory`
- **Additional Data Sources**: Extend the data generation module
- **Different Monitoring**: Modify the file sensor in the inference DAG
- **Custom Processing**: Add new tasks to the Airflow DAGs

## Dependencies

Key new dependencies for homework4:

- `apache-airflow`: Workflow orchestration
- `apache-airflow-providers-file-sensors`: File system monitoring

All dependencies are listed in `pyproject.toml`.

## Contributing

When making changes:

1. Update configuration in `params.yaml` if needed
2. Test with `./test_inference.py`
3. Verify Airflow DAGs in the UI
4. Update documentation as needed
