"""
Test script for the online inference service
"""

import requests
import json
from datetime import datetime

def test_service():
    """Test the online inference service"""
    base_url = "http://localhost:8000"
    
    print("=== Testing Online Inference Service ===")
    
    # Test health check
    print("\n1. Testing health check...")
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            health_data = response.json()
            print(f"✓ Health check passed: {health_data}")
        else:
            print(f"✗ Health check failed: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("✗ Cannot connect to service. Make sure it's running on localhost:8000")
        return False
    
    # Test model info
    print("\n2. Testing model info...")
    try:
        response = requests.get(f"{base_url}/model/info")
        if response.status_code == 200:
            model_info = response.json()
            print(f"✓ Model info: {model_info}")
        else:
            print(f"✗ Model info failed: {response.status_code}")
    except Exception as e:
        print(f"✗ Model info error: {e}")
    
    # Test single prediction
    print("\n3. Testing single prediction...")
    try:
        prediction_request = {
            "driver_id": 1001,
            "event_timestamp": datetime.now().isoformat()
        }
        
        response = requests.post(
            f"{base_url}/predict",
            json=prediction_request
        )
        
        if response.status_code == 200:
            prediction = response.json()
            print(f"✓ Single prediction: {prediction}")
        else:
            print(f"✗ Single prediction failed: {response.status_code}")
            print(f"Error: {response.text}")
    except Exception as e:
        print(f"✗ Single prediction error: {e}")
    
    # Test batch prediction
    print("\n4. Testing batch prediction...")
    try:
        batch_request = {
            "driver_ids": [1001, 1002, 1003],
            "event_timestamp": datetime.now().isoformat()
        }
        
        response = requests.post(
            f"{base_url}/predict_batch",
            json=batch_request
        )
        
        if response.status_code == 200:
            batch_prediction = response.json()
            print(f"✓ Batch prediction: {batch_prediction}")
        else:
            print(f"✗ Batch prediction failed: {response.status_code}")
            print(f"Error: {response.text}")
    except Exception as e:
        print(f"✗ Batch prediction error: {e}")
    
    # Test driver features
    print("\n5. Testing driver features...")
    try:
        response = requests.get(f"{base_url}/drivers/1001/features")
        
        if response.status_code == 200:
            features = response.json()
            print(f"✓ Driver features: {features}")
        else:
            print(f"✗ Driver features failed: {response.status_code}")
            print(f"Error: {response.text}")
    except Exception as e:
        print(f"✗ Driver features error: {e}")
    
    print("\n=== Service testing completed ===")
    return True

if __name__ == "__main__":
    test_service()
