# Multi-stage build for ML application
FROM python:3.10-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Set work directory
WORKDIR /app

# Copy uv configuration
COPY uv.lock pyproject.toml ./

# Install uv
RUN pip install uv

# Install dependencies
RUN uv sync --frozen --no-dev

# Production stage
FROM base as production

# Create non-root user
RUN groupadd -r mluser && useradd -r -g mluser mluser

# Copy application code
COPY --chown=mluser:mluser . .

# Set ownership and permissions
RUN chown -R mluser:mluser /app && \
    chmod -R 755 /app

# Switch to non-root user
USER mluser

# Expose port for potential web interface
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python -c "import sklearn; import pandas; print('OK')" || exit 1

# Default command
CMD ["uv", "run", "python", "-m", "homework4.pipeline", "--params", "params.yaml"]

# Development stage
FROM base as development

# Install development dependencies
RUN uv sync --frozen --dev

# Copy application code
COPY . .

# Set development command
CMD ["uv", "run", "python", "-m", "pytest", "tests/", "-v"]

# Testing stage
FROM development as testing

# Run tests
RUN uv run pytest tests/ -v --cov=homework2 --cov=homework3 --cov=homework4

# MLFlow stage with AWS credentials
FROM production as mlflow

# Install MLFlow and additional dependencies
RUN uv add mlflow boto3

# Create MLFlow directory
RUN mkdir -p /app/mlflow

# Set MLFlow environment variables
ENV MLFLOW_S3_ENDPOINT_URL=https://storage.yandexcloud.net \
    AWS_ACCESS_KEY_ID=YCAJE7EasWFd2LIH_j9tbt1Ar \
    AWS_SECRET_ACCESS_KEY=YCP5frOh73GPSCHB8_1OhKw7Nk259ak4wlLSFhoF \
    MLFLOW_TRACKING_URI=http://89.169.171.107:8000

# Create directories for MLFlow
RUN mkdir -p /app/mlruns /app/mlartifacts

# MLFlow command
CMD ["uv", "run", "mlflow", "server", "--host", "0.0.0.0", "--port", "8000", "--default-artifact-root", "/app/mlartifacts"]

# Inference stage
FROM production as inference

# Copy inference script
COPY --chown=mluser:mluser test_inference.py ./

# Create directories for data and results
RUN mkdir -p /app/data /app/results /app/models

# Inference command
CMD ["uv", "run", "python", "test_inference.py", "--output", "/app/results"]

# Airflow stage
FROM production as airflow

# Install Airflow and dependencies
RUN uv add apache-airflow apache-airflow-providers-file-sensors

# Copy Airflow DAGs
COPY --chown=mluser:mluser homework4/dags/ /app/homework4/dags/

# Set Airflow environment variables
ENV AIRFLOW_HOME=/app/airflow \
    AIRFLOW__CORE__EXECUTOR=LocalExecutor \
    AIRFLOW__CORE__SQL_ALCHEMY_CONN=sqlite:///airflow.db \
    AIRFLOW__CORE__LOAD_EXAMPLES=False \
    AIRFLOW__API__AUTH_BACKENDS=airflow.api.auth.backend.basic_auth \
    AIRFLOW__CORE__STORE_SERIALIZED_DAGS=True \
    AIRFLOW__CORE__STORE_DAG_CODE=True \
    AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=False

# Create Airflow directories
RUN mkdir -p /app/airflow /app/airflow/dags /app/airflow/logs /app/airflow/plugins

# Copy DAGs to Airflow directory
RUN cp -r /app/homework4/dags/* /app/airflow/dags/

# Airflow command
CMD ["uv", "run", "airflow", "standalone"]

# Jupyter stage for development
FROM development as jupyter

# Install Jupyter
RUN uv add jupyter jupyterlab

# Create Jupyter directory
RUN mkdir -p /app/notebooks

# Expose Jupyter port
EXPOSE 8888

# Jupyter command
CMD ["uv", "run", "jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--NotebookApp.token=''"]
