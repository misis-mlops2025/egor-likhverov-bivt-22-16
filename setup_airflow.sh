#!/bin/bash

# Airflow Setup Script for Homework4
# This script sets up Airflow and configures it for the homework4 project

set -e

echo "Setting up Airflow for Homework4 ML Pipeline..."

# Create necessary directories
echo "Creating Airflow directories..."
mkdir -p airflow/dags
mkdir -p airflow/logs
mkdir -p airflow/plugins
mkdir -p /opt/data
mkdir -p inference_results

# Copy DAGs to Airflow directory
echo "Copying DAGs to Airflow directory..."
cp -r homework4/dags/* airflow/dags/

# Set permissions
echo "Setting permissions..."
chmod 755 airflow/dags
chmod 755 /opt/data
chmod 755 inference_results

# Create Airflow configuration file
echo "Creating Airflow configuration..."
cat > airflow/airflow.cfg << 'EOF'
[core]
dags_folder = /home/egorl/egor-likhverov-bivt-22-16/airflow/dags
base_log_folder = /home/egorl/egor-likhverov-bivt-22-16/airflow/logs
plugins_folder = /home/egorl/egor-likhverov-bivt-22-16/airflow/plugins
executor = LocalExecutor
sql_alchemy_conn = sqlite:///airflow/airflow.db
load_examples = False
default_timezone = UTC

[webserver]
default_ui_timezone = UTC

[scheduler]
child_process_log_directory = /home/egorl/egor-likhverov-bivt-22-16/airflow/logs/scheduler

[cli]
api_client = airflow.api.client.local_client
endpoint_url = http://localhost:8080

[logging]
base_log_folder = /home/egorl/likhverov-bivt-22-16/airflow/logs
remote_logging = False
log_level = INFO
fab_logging_level = WARN

[operators]
default_cpus = 1
default_ram = 512
default_disk = 512
default_gpus = 0
EOF

# Initialize Airflow database
echo "Initializing Airflow database..."
export AIRFLOW_HOME=$(pwd)/airflow
airflow db init

# Create Airflow user
echo "Creating Airflow user..."
airflow users create \
    --username admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@example.com \
    --password admin

echo "Airflow setup completed!"
echo ""
echo "To start Airflow:"
echo "1. Set AIRFLOW_HOME: export AIRFLOW_HOME=\$(pwd)/airflow"
echo "2. Start scheduler: airflow scheduler"
echo "3. Start webserver: airflow webserver --port 8080"
echo ""
echo "Access Airflow UI at: http://localhost:8080"
echo "Login with username: admin, password: admin"
