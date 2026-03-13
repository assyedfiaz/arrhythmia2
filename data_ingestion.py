import os
import zipfile
import numpy as np
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

# Configuration
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PRIMARY_DIR = os.path.join(DATA_DIR, "primary")
SECONDARY_DIR = os.path.join(DATA_DIR, "secondary")
COMPETITION_NAME = "child-mind-institute-detect-sleep-states"

def setup_directories():
    """Create necessary directories if they don't exist."""
    print("Setting up directory structure...")
    os.makedirs(PRIMARY_DIR, exist_ok=True)
    os.makedirs(SECONDARY_DIR, exist_ok=True)
    print(f"Directories created:\n - {PRIMARY_DIR}\n - {SECONDARY_DIR}")

def download_dataset():
    """Download and extract the competition dataset from Kaggle."""
    print(f"Authenticating with Kaggle API...")
    
    # Check for local kaggle.json in project root
    local_kaggle_path = os.path.join(PROJECT_ROOT, "kaggle.json")
    if os.path.exists(local_kaggle_path):
        print(f"Found local kaggle.json at {local_kaggle_path}. Loading credentials...")
        import json
        with open(local_kaggle_path, 'r') as f:
            creds = json.load(f)
            os.environ['KAGGLE_USERNAME'] = creds['username']
            os.environ['KAGGLE_KEY'] = creds['key']
    
    api = KaggleApi()
    api.authenticate()

    print(f"Downloading competition data: {COMPETITION_NAME}...")
    # direct download to primary folder
    # Note: This might take time depending on network speed
    try:
        api.competition_download_files(
            COMPETITION_NAME, 
            path=PRIMARY_DIR, 
            quiet=False
        )
        print("Download complete.")
        
        # Check for zip files and extract
        for item in os.listdir(PRIMARY_DIR):
            if item.endswith(".zip"):
                zip_path = os.path.join(PRIMARY_DIR, item)
                print(f"Extracting {item}...")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(PRIMARY_DIR)
                print(f"Extracted. removing zip file to save space.")
                os.remove(zip_path) # Optional: cleanup
    except Exception as e:
        print(f"Error downloading/extracting data: {e}")
        print("Please ensure you have accepted the competition rules on Kaggle and have a valid kaggle.json.")

def inject_noise(df, noise_type="gaussian", level=0.05):
    """
    Injects noise into numerical sensor columns.
    
    Args:
        df: Pandas DataFrame containing sensor data.
        noise_type: 'gaussian' or 'laplacian'.
        level: Standard deviation (scale) of the noise.
    
    Returns:
        DataFrame with noise injected.
    """
    noisy_df = df.copy()
    
    # Identify sensor columns. In CMI dataset, these are typically 'anglez' and 'enmo'
    # The prompt explicitly asks for X, Y, Z axes. Since the specific dataset
    # primarily uses anglez/enmo (derived), we will apply to those if x,y,z aren't found,
    # or apply to x,y,z if they exist (handling hypothetical raw data).
    
    target_cols = [col for col in ['x', 'y', 'z', 'anglez', 'enmo'] if col in df.columns]
    
    if not target_cols:
        print("Warning: No accelerometry columns (x, y, z, anglez, enmo) found to inject noise.")
        return noisy_df

    print(f"Injecting {noise_type} noise into columns: {target_cols}")

    rows, cols = noisy_df[target_cols].shape
    
    if noise_type == "gaussian":
        # Gaussian noise: N(0, level)
        noise = np.random.normal(0, level, (rows, cols))
    elif noise_type == "laplacian":
        # Laplacian noise: Lap(0, level)
        noise = np.random.laplace(0, level, (rows, cols))
    else:
        raise ValueError("Unsupported noise type. Use 'gaussian' or 'laplacian'.")

    noisy_df[target_cols] = noisy_df[target_cols] + noise
    return noisy_df

def generate_secondary_datasets():
    """Load primary data, inject noise, and save secondary datasets."""
    train_file = os.path.join(PRIMARY_DIR, "train_series.parquet")
    
    if not os.path.exists(train_file):
        print(f"Primary data file not found: {train_file}")
        print("Skipping secondary dataset generation.")
        return

    print(f"Loading sample from {train_file}...")
    # Load a sample (e.g., first 10,000 rows) to avoid creating massive duplicate files during testing
    # In production/full run, you might want to process the whole file in chunks.
    try:
        df = pd.read_parquet(train_file).head(10000) 
        print(f"Loaded sample of shape {df.shape}")
        
        # 1. Generate Gaussian Noised Data
        print("Generating Gaussian noise dataset...")
        df_gaussian = inject_noise(df, noise_type="gaussian", level=0.1)
        output_gaussian = os.path.join(SECONDARY_DIR, "train_series_gaussian.parquet")
        df_gaussian.to_parquet(output_gaussian)
        print(f"Saved: {output_gaussian}")

        # 2. Generate Laplacian Noised Data
        print("Generating Laplacian noise dataset...")
        df_laplacian = inject_noise(df, noise_type="laplacian", level=0.1)
        output_laplacian = os.path.join(SECONDARY_DIR, "train_series_laplacian.parquet")
        df_laplacian.to_parquet(output_laplacian)
        print(f"Saved: {output_laplacian}")
        
    except Exception as e:
        print(f"Error processing parquet file: {e}")

if __name__ == "__main__":
    setup_directories()
    download_dataset()
    generate_secondary_datasets()
    print("Data ingestion pipeline completed.")
