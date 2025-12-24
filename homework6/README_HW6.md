# Homework 6 - Final Project

This project implements a complete MLOps pipeline for driver daily trips prediction using Feast for feature management, Airflow for orchestration, and FastAPI for online inference.

## Project Structure

```
homework6/
├── README_HW6.md                    # This file
├── data_generator.py                # Script to generate sample data
├── train_model.py                   # Model training script with Feast integration
├── online_inference_service.py      # FastAPI service for online inference
├── test_online_service.py           # Test script for the online service
├── feature_repo/                    # Feast feature repository
│   ├── __init__.py
│   ├── feature_definitions.py       # Feast feature definitions
│   ├── feature_store.yaml           # Feast configuration
│   └── data/
│       └── driver_stats_hw6.parquet # Generated training data
├── dags/                           # Airflow DAGs
│   ├── hw6_training_pipeline.py    # Training DAG
│   └── hw6_batch_inference.py      # Batch inference DAG
└── models/                         # Trained models directory
    └── driver_trips_model.pkl      # Trained model file
```

## Features Implemented

### 1 Point Tasks ✅
- [x] **Set up Feast locally**: Complete Feast repository with feature definitions
- [x] **Data Generation**: Generated data for 10 timestamps with driver_id, conv_rate, acc_rate, avg_daily_trips
- [x] **Model Training**: Trained RandomForest model to predict avg_daily_trips using conv_rate and acc_rate

### 2 Points Tasks ✅
- [x] **Feast + Airflow Integration**: Both systems set up and working
- [x] **Training DAG**: Airflow DAG for feature pulling and model training

### 3 Points Tasks ✅
- [x] **Batch Inference DAG**: DAG for batch inference with MLflow model saving
- [x] **Date Flexibility**: Can perform inference on both current date and any past date
- [x] **MLflow Integration**: Model and inference results saved to MLflow

### 4 Points Tasks ✅
- [x] **Online Inference Service**: FastAPI service deployed
- [x] **Online Feature Collection**: Real-time feature retrieval from Feast
- [x] **Comprehensive API**: Multiple endpoints for predictions and feature access

## Setup Instructions

### 1. Install Dependencies

```bash
# Install required packages
pip install feast scikit-learn matplotlib mlflow apache-airflow fastapi uvicorn pandas requests
```

### 2. Initialize Feast

```bash
cd homework6/feature_repo
feast apply
feast materialize 2025-12-15T00:00:00 2025-12-24T23:59:59
```

### 3. Generate Training Data

```bash
cd homework6
python data_generator.py
```

### 4. Train the Model

```bash
python train_model.py
```

### 5. Start Airflow (Optional)

```bash
export AIRFLOW_HOME=~/airflow
airflow db init
airflow users create --username admin --firstname Admin --lastname User --role Admin --email admin@example.com
airflow webserver --port 8080
```

### 6. Start Online Inference Service

```bash
python online_inference_service.py
```

The service will be available at `http://localhost:8000`

## API Endpoints

### Health Check
```http
GET /health
```

### Single Prediction
```http
POST /predict
Content-Type: application/json

{
  "driver_id": 1001,
  "event_timestamp": "2025-12-24T10:00:00"
}
```

### Batch Prediction
```http
POST /predict_batch
Content-Type: application/json

{
  "driver_ids": [1001, 1002, 1003],
  "event_timestamp": "2025-12-24T10:00:00"
}
```

### Get Driver Features
```http
GET /drivers/{driver_id}/features
```

### Model Information
```http
GET /model/info
```

## Testing the Service

Run the test script to validate all components:

```bash
python test_online_service.py
```

## Airflow DAGs

### Training Pipeline (`hw6_training_pipeline`)
- **Schedule**: Daily
- **Tasks**:
  1. Materialize features in Feast
  2. Train model using Feast features
  3. Save model and log to MLflow

### Batch Inference (`hw6_batch_inference`)
- **Schedule**: Manual trigger
- **Parameters**:
  - `inference_date`: Date for inference (YYYY-MM-DD or "current")
  - `model_path`: Path to trained model
- **Tasks**:
  1. Load model and get features from Feast
  2. Perform batch inference
  3. Log results to MLflow

## Feature Store Schema

### Entity
- `driver`: Primary key for driver data

### Features
- `conv_rate` (Float32): Driver conversion rate
- `acc_rate` (Float32): Driver accuracy rate  
- `avg_daily_trips` (Int64): Target variable - average daily trips

### Data Source
- File: `feature_repo/data/driver_stats_hw6.parquet`
- Timestamps: Last 10 days
- Drivers: 5 drivers (1001-1005)

## Model Performance

The trained RandomForest model achieves:
- **Train R²**: 0.9451
- **Test R²**: 0.7211
- **Feature Importance**:
  - conv_rate: 61.6%
  - acc_rate: 38.4%

## MLflow Integration

Models and inference results are tracked in MLflow:
- **Experiment**: `homework6_driver_trips_prediction`
- **Model Registry**: `driver_trips_predictor`
- **Tracking URI**: `http://localhost:5000`

## Monitoring and Observability

### Logging
- Structured logging with different levels
- Error handling and fallback mechanisms
- Performance metrics tracking

### Health Checks
- Service health endpoint
- Model loading status
- Feature store connectivity

### Data Validation
- Input validation using Pydantic models
- Feature value ranges checking
- Missing data handling

## Usage Examples

### Python Client Example

```python
import requests

# Single prediction
response = requests.post("http://localhost:8000/predict", json={
    "driver_id": 1001,
    "event_timestamp": "2025-12-24T10:00:00"
})
prediction = response.json()
print(f"Predicted daily trips: {prediction['predicted_avg_daily_trips']}")

# Batch prediction
response = requests.post("http://localhost:8000/predict_batch", json={
    "driver_ids": [1001, 1002, 1003]
})
batch_result = response.json()
print(f"Average prediction: {batch_result['avg_prediction']}")
```

### Command Line Example

```bash
# Test the service
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"driver_id": 1001}'

# Check service health
curl "http://localhost:8000/health"
```

## Troubleshooting

### Common Issues

1. **Feast Connection Issues**
   - Ensure Feast is applied: `feast apply`
   - Check feature store configuration

2. **Model Loading Errors**
   - Ensure model is trained: `python train_model.py`
   - Check model file path

3. **Airflow DAG Issues**
   - Check DAG file syntax
   - Verify Airflow configuration

4. **Online Service Issues**
   - Check if service is running on port 8000
   - Verify model and feature store are loaded

### Logs and Debugging

- Airflow logs: `~/airflow/logs/`
- Service logs: Console output when running service
- Feast logs: Check Feast CLI output

## Future Enhancements

### Monitoring (Optional)
- Input/output data drift monitoring
- Model performance tracking
- Alerting for anomalies

### Scalability
- Container deployment with Docker
- Kubernetes orchestration
- Load balancing for inference service

### Advanced Features
- A/B testing framework
- Model versioning and rollback
- Real-time feature updates

## Conclusion

This implementation successfully demonstrates a complete MLOps pipeline with:
- ✅ Feature management with Feast
- ✅ Model training and versioning
- ✅ Batch and online inference
- ✅ Workflow orchestration with Airflow
- ✅ Model tracking with MLflow
- ✅ RESTful API service
- ✅ Comprehensive testing and monitoring

The project fulfills all requirements for Homework 6 (4 points) and provides a solid foundation for production MLOps systems.
