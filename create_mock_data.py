import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

# Configuration
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PRIMARY_DIR = os.path.join(DATA_DIR, "primary")
SECONDARY_DIR = os.path.join(DATA_DIR, "secondary")

# Create dirs
os.makedirs(PRIMARY_DIR, exist_ok=True)
os.makedirs(SECONDARY_DIR, exist_ok=True)

def create_mock_series(n_steps=20000):
    print(f"Generating mock series data with {n_steps} steps...")
    
    # Generate Time
    start_time = datetime(2023, 1, 1, 12, 0, 0)
    timestamps = [start_time + timedelta(seconds=5*i) for i in range(n_steps)]
    timestamps_str = [t.isoformat() for t in timestamps]
    
    # Generate Features (Sinusoidal for distinct visualization)
    steps = np.arange(n_steps)
    anglez = 45 * np.sin(steps / 500) + np.random.normal(0, 5, n_steps)
    enmo = 0.1 * np.abs(np.cos(steps / 500)) + np.random.exponential(0.01, n_steps)
    
    df = pd.DataFrame({
        'series_id': ['mock_series_1'] * n_steps,
        'step': steps,
        'timestamp': timestamps_str,
        'anglez': anglez,
        'enmo': enmo
    })
    
    return df

def create_mock_events(n_events=10):
    print(f"Generating mock events...")
    data = {
        'series_id': ['mock_series_1'] * n_events,
        'step': np.linspace(1000, 19000, n_events, dtype=int),
        'timestamp': [datetime.now().isoformat()] * n_events,
        'event': ['onset', 'wakeup'] * (n_events // 2)
    }
    return pd.DataFrame(data)

def main():
    # 1. Primary Data
    df_series = create_mock_series()
    series_path = os.path.join(PRIMARY_DIR, "train_series.parquet")
    df_series.to_parquet(series_path)
    print(f"Saved mock primary series to {series_path}")
    
    df_events = create_mock_events()
    events_path = os.path.join(PRIMARY_DIR, "train_events.csv")
    df_events.to_csv(events_path, index=False)
    print(f"Saved mock events to {events_path}")

    # 2. Secondary Data (as per data_ingestion logic)
    # Gaussian
    df_gauss = df_series.copy()
    noise_g = np.random.normal(0, 5, len(df_gauss))
    df_gauss['anglez'] += noise_g
    df_gauss['enmo'] += np.random.normal(0, 0.05, len(df_gauss))
    
    gauss_path = os.path.join(SECONDARY_DIR, "train_series_gaussian.parquet")
    df_gauss.to_parquet(gauss_path)
    print(f"Saved mock gaussian series to {gauss_path}")

    # Laplacian
    df_lap = df_series.copy()
    noise_l = np.random.laplace(0, 5, len(df_lap))
    df_lap['anglez'] += noise_l
    df_lap['enmo'] += np.random.laplace(0, 0.05, len(df_lap))
    
    lap_path = os.path.join(SECONDARY_DIR, "train_series_laplacian.parquet")
    df_lap.to_parquet(lap_path)
    print(f"Saved mock laplacian series to {lap_path}")

if __name__ == "__main__":
    main()
