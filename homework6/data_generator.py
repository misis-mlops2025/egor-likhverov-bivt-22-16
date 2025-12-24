import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def examine_existing_data():
    """Examine the existing parquet data to understand the structure"""
    try:
        df = pd.read_parquet("feature_repo/data/driver_stats.parquet")
        print("Existing data structure:")
        print(df.head())
        print(f"\nData shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Data types:\n{df.dtypes}")
        print(f"Unique driver_ids: {df['driver_id'].unique()}")
        return df
    except Exception as e:
        print(f"Error reading existing data: {e}")
        return None

def generate_homework_data():
    """Generate data for 10 timestamps with multiple driver_ids"""
    # Define parameters
    num_timestamps = 10
    num_drivers = 5  # Let's use 5 different drivers
    driver_ids = [1001, 1002, 1003, 1004, 1005]
    
    # Generate timestamps for the last 10 days
    end_date = datetime.now()
    timestamps = [end_date - timedelta(days=i) for i in range(num_timestamps)]
    
    data = []
    
    for driver_id in driver_ids:
        for i, timestamp in enumerate(timestamps):
            # Generate realistic features with some correlation
            # conv_rate and acc_rate should correlate with avg_daily_trips
            base_conv_rate = random.uniform(0.3, 0.8)
            base_acc_rate = random.uniform(0.4, 0.9)
            
            # Add some time-based variation
            time_factor = 1 + 0.1 * np.sin(i * np.pi / 5)  # Sinusoidal variation
            
            conv_rate = np.clip(base_conv_rate * time_factor + random.uniform(-0.1, 0.1), 0.1, 0.95)
            acc_rate = np.clip(base_acc_rate * time_factor + random.uniform(-0.1, 0.1), 0.2, 0.98)
            
            # avg_daily_trips should correlate with conv_rate and acc_rate
            # Higher conversion and accuracy rates should lead to more trips
            avg_daily_trips = int(
                20 + conv_rate * 30 + acc_rate * 25 + random.uniform(-5, 5)
            )
            avg_daily_trips = np.clip(avg_daily_trips, 5, 80)
            
            data.append({
                'driver_id': driver_id,
                'event_timestamp': timestamp,
                'created': timestamp,  # Same as event_timestamp for simplicity
                'conv_rate': float(conv_rate),
                'acc_rate': float(acc_rate),
                'avg_daily_trips': avg_daily_trips
            })
    
    df = pd.DataFrame(data)
    print(f"Generated {len(df)} records for {num_drivers} drivers over {num_timestamps} timestamps")
    print(f"Date range: {df['event_timestamp'].min()} to {df['event_timestamp'].max()}")
    
    return df

def save_data(df, filename="feature_repo/data/driver_stats_hw6.parquet"):
    """Save the generated data to parquet file"""
    df.to_parquet(filename, index=False)
    print(f"Data saved to {filename}")
    
    # Display sample of generated data
    print("\nSample of generated data:")
    print(df.head(10))
    
    # Display statistics
    print("\nData statistics:")
    print(df.describe())

if __name__ == "__main__":
    print("=== Homework 6 Data Generation ===")
    
    # Examine existing data
    print("\n1. Examining existing data...")
    existing_df = examine_existing_data()
    
    # Generate new data
    print("\n2. Generating homework data...")
    hw6_df = generate_homework_data()
    
    # Save the data
    print("\n3. Saving generated data...")
    save_data(hw6_df)
    
    print("\n=== Data generation complete ===")
