# Homework 3 - DVC Pipeline Implementation

This implementation introduces DVC (Data Version Control) to manage the ML pipeline with proper data versioning, reproducibility, and experiment tracking.

## Overview

The project has been enhanced with DVC to provide:
- **Data Version Control**: Track datasets, models, and metrics
- **Pipeline Automation**: Reproducible ML pipelines with stages
- **Configuration Management**: YAML-based parameter configuration
- **No Hardcoded Values**: Everything is configurable through parameters

## Project Structure

```
├── dvc.yaml                 # DVC pipeline definition
├── params.yaml              # Pipeline parameters
├── dvc.lock                 # Pipeline execution lock file
├── .dvc/                    # DVC configuration
├── .dvcignore               # DVC ignore file
├── data/                    # Data directories
│   ├── raw/                 # Raw datasets
│   ├── processed/           # Processed datasets
│   ├── external/            # External data
│   └── storage/             # DVC local storage
├── models/                  # Trained models (DVC tracked)
├── metrics/                 # Evaluation metrics (DVC tracked)
├── plots/                   # Visualization plots (DVC tracked)
└── homework3/               # Updated ML pipeline code
    ├── config.py            # Enhanced configuration with DVC paths
    ├── pipeline.py          # Pipeline with DVC stage support
    ├── data_generation.py   # Data generation with CSV output
    ├── train.py             # Training with metrics saving
    └── model_factory.py     # Model creation (unchanged)
```

## DVC Pipeline Stages

The pipeline consists of three main stages defined in `dvc.yaml`:

### 1. Prepare Stage
- **Command**: `python -m homework3.pipeline prepare`
- **Purpose**: Generate and split dataset
- **Inputs**: Configuration parameters
- **Outputs**: 
  - `data/raw/features.csv`
  - `data/raw/labels.csv`
  - `data/processed/train_features.csv`
  - `data/processed/train_labels.csv`
  - `data/processed/test_features.csv`
  - `data/processed/test_labels.csv`

### 2. Train Stage
- **Command**: `python -m homework3.pipeline train`
- **Purpose**: Train ML model
- **Dependencies**: Processed training data
- **Outputs**: Trained models in `models/` directory

### 3. Evaluate Stage
- **Command**: `python -m homework3.pipeline evaluate`
- **Purpose**: Evaluate trained model
- **Dependencies**: Trained model and test data
- **Metrics**: `metrics/metrics.json`

## Usage

### Running Individual Stages

```bash
# Run data preparation
python -m homework3.pipeline prepare

# Run model training
python -m homework3.pipeline train

# Run model evaluation
python -m homework3.pipeline evaluate
```

### Running Complete Pipeline

```bash
# Run all stages using DVC
dvc repro

# Or run full pipeline directly
python -m homework3.pipeline
```

### DVC Commands

```bash
# Check pipeline status
dvc status

# Show metrics
dvc metrics show

# Show pipeline dependencies
dvc dag

# Push data to remote storage
dvc push

# Pull data from remote storage
dvc pull
```

## Configuration

All parameters are configurable through `params.yaml`:

```yaml
data:
  n_samples: 1000
  n_features: 20
  n_informative: 15
  n_redundant: 5
  n_classes: 2
  random_state: 42
  test_size: 0.2

model:
  model_type: logistic_regression
  # ... model-specific parameters

dvc:
  data_dir: data
  raw_data_dir: data/raw
  processed_data_dir: data/processed
  models_dir: models
  metrics_dir: metrics
  # ... other path configurations
```

## Key Features

### 1. No Hardcoded Values
- All paths and parameters are configurable
- YAML-based configuration system
- Environment-specific configurations supported

### 2. Data Versioning
- DVC tracks all data files
- Automatic caching and deduplication
- Remote storage support configured

### 3. Reproducibility
- Complete pipeline reproducibility
- Parameter tracking
- Dependency management

### 4. Metrics Tracking
- Automatic metrics collection
- JSON-based metrics storage
- DVC metrics comparison

### 5. Model Versioning
- Models tracked by DVC
- Automatic versioning on changes
- Easy model rollback

## Example Workflow

1. **Modify Parameters**: Edit `params.yaml` to change dataset size, model type, etc.
2. **Run Pipeline**: `dvc repro` to execute affected stages
3. **Check Results**: `dvc metrics show` to view performance
4. **Compare Experiments**: Use DVC to compare different parameter sets
5. **Commit Changes**: Git tracks configuration and DVC files

## Benefits Over Previous Implementation

1. **Data Management**: Proper data versioning instead of manual file handling
2. **Reproducibility**: Complete pipeline reproducibility with dependency tracking
3. **Scalability**: Easy to extend to cloud storage and distributed computing
4. **Collaboration**: Team members can share data and models through DVC
5. **Experiment Tracking**: Built-in experiment comparison and metrics tracking
6. **Configuration Management**: Centralized, version-controlled configuration

## Git Integration

The following files are tracked by Git:
- `dvc.yaml` - Pipeline definition
- `params.yaml` - Configuration parameters
- `dvc.lock` - Pipeline execution state
- `.dvc/config` - DVC configuration
- `homework3/` - Pipeline code
- `.dvcignore` - DVC ignore rules
- `.gitignore` - Updated for DVC

Data files, models, and metrics are tracked by DVC, not Git, ensuring efficient repository management.
