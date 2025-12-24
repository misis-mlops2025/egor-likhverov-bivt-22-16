import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import os
from feast import FeatureStore
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

class ModelTrainer:
    def __init__(self, repo_path="feature_repo"):
        self.repo_path = repo_path
        self.store = FeatureStore(repo_path=repo_path)
        self.model = None
        self.metrics = {}
        
    def get_training_data(self):
        """Get training data from Feast feature store"""
        print("Getting training data from Feast...")
        
        # Get entity data (driver_ids and timestamps)
        entity_df = pd.DataFrame([
            {"driver_id": 1001, "event_timestamp": datetime.now() - timedelta(days=i)}
            for i in range(10)
        ] + [
            {"driver_id": 1002, "event_timestamp": datetime.now() - timedelta(days=i)}
            for i in range(10)
        ] + [
            {"driver_id": 1003, "event_timestamp": datetime.now() - timedelta(days=i)}
            for i in range(10)
        ] + [
            {"driver_id": 1004, "event_timestamp": datetime.now() - timedelta(days=i)}
            for i in range(10)
        ] + [
            {"driver_id": 1005, "event_timestamp": datetime.now() - timedelta(days=i)}
            for i in range(10)
        ])
        
        # Get features from Feast
        training_data = self.store.get_historical_features(
            entity_df=entity_df,
            features=[
                "driver_hourly_stats:conv_rate",
                "driver_hourly_stats:acc_rate", 
                "driver_hourly_stats:avg_daily_trips"
            ]
        ).to_df()
        
        print(f"Retrieved {len(training_data)} training samples")
        print("Training data sample:")
        print(training_data.head())
        
        return training_data
    
    def prepare_data(self, data):
        """Prepare data for training"""
        # Remove rows with missing values
        data = data.dropna()
        
        # Define features and target
        features = ['conv_rate', 'acc_rate']
        target = 'avg_daily_trips'
        
        X = data[features]
        y = data[target]
        
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        return X, y, features, target
    
    def train_model(self, X, y):
        """Train the model"""
        print("Training model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Initialize and train model
        self.model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            max_depth=10
        )
        
        self.model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)
        
        # Calculate metrics
        self.metrics = {
            'train_mse': mean_squared_error(y_train, y_train_pred),
            'test_mse': mean_squared_error(y_test, y_test_pred),
            'train_r2': r2_score(y_train, y_train_pred),
            'test_r2': r2_score(y_test, y_test_pred)
        }
        
        print("Training completed!")
        print(f"Train MSE: {self.metrics['train_mse']:.4f}")
        print(f"Test MSE: {self.metrics['test_mse']:.4f}")
        print(f"Train R²: {self.metrics['train_r2']:.4f}")
        print(f"Test R²: {self.metrics['test_r2']:.4f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nFeature Importance:")
        print(feature_importance)
        
        return X_train, X_test, y_train, y_test
    
    def save_model(self, model_path="models/driver_trips_model.pkl"):
        """Save the trained model"""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        print(f"Model saved to {model_path}")
        return model_path
    
    def log_to_mlflow(self, X_train, X_test, y_train, y_test):
        """Log model and metrics to MLflow"""
        print("Logging to MLflow...")
        
        # Set MLflow tracking
        mlflow.set_tracking_uri("http://localhost:5000")
        mlflow.set_experiment("homework6_driver_trips_prediction")
        
        with mlflow.start_run(run_name=f"driver_trips_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
            # Log parameters
            mlflow.log_params({
                'n_estimators': 100,
                'max_depth': 10,
                'random_state': 42,
                'test_size': 0.2
            })
            
            # Log metrics
            mlflow.log_metrics(self.metrics)
            
            # Log model
            mlflow.sklearn.log_model(
                self.model, 
                "model",
                registered_model_name="driver_trips_predictor"
            )
            
            # Log feature importance
            feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': self.model.feature_importances_
            })
            
            # Save and log feature importance plot
            plt.figure(figsize=(10, 6))
            plt.bar(feature_importance['feature'], feature_importance['importance'])
            plt.title('Feature Importance')
            plt.xlabel('Features')
            plt.ylabel('Importance')
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            plot_path = "feature_importance.png"
            plt.savefig(plot_path)
            mlflow.log_artifact(plot_path)
            plt.close()
            
            print(f"MLflow run ID: {run.info.run_id}")
            print("Model logged to MLflow successfully!")
            
            return run.info.run_id

def main():
    """Main training pipeline"""
    print("=== Homework 6 Model Training ===")
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Get training data
    training_data = trainer.get_training_data()
    
    # Prepare data
    X, y, features, target = trainer.prepare_data(training_data)
    
    # Train model
    X_train, X_test, y_train, y_test = trainer.train_model(X, y)
    
    # Save model locally
    model_path = trainer.save_model()
    
    # Log to MLflow (if MLflow is available)
    try:
        run_id = trainer.log_to_mlflow(X_train, X_test, y_train, y_test)
        print(f"Model logged to MLflow with run ID: {run_id}")
    except Exception as e:
        print(f"MLflow logging failed (this is expected if MLflow server is not running): {e}")
    
    print("\n=== Training completed successfully ===")
    print(f"Model saved to: {model_path}")
    print(f"Features used: {features}")
    print(f"Target variable: {target}")

if __name__ == "__main__":
    main()
