import os
import numpy as np
import pandas as pd
from scipy.stats import zscore

# Configuration for paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PRIMARY_DIR = os.path.join(DATA_DIR, "primary")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

# Window Configuration
WINDOW_SIZE_MIN = 5
SAMPLING_RATE_SEC = 5
SAMPLES_PER_WINDOW = (WINDOW_SIZE_MIN * 60) // SAMPLING_RATE_SEC

class QVFSDataProcessor:
    def __init__(self):
        print("Initializing QVFS Data Processor (Pandas Backend)...")
        os.makedirs(PROCESSED_DIR, exist_ok=True)

    def load_data(self):
        """Loads Parquet data from primary directory."""
        path = os.path.join(PRIMARY_DIR, "train_series.parquet")
        print(f"Loading data from: {path}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Source file not found: {path}")
        return pd.read_parquet(path)

    def normalize_signals(self, df):
        """Applies Z-score normalization."""
        print("Normalizing signals (Z-score)...")
        df['norm_anglez'] = zscore(df['anglez'])
        df['norm_enmo'] = zscore(df['enmo'])
        return df

    def segment_windows(self, df):
        """Segments data into non-overlapping 5-minute windows."""
        print(f"Segmenting into {WINDOW_SIZE_MIN}-minute windows...")
        
        # Determine number of full windows per series
        results = []
        
        for series_id, group in df.groupby('series_id'):
            n_samples = len(group)
            n_windows = n_samples // SAMPLES_PER_WINDOW
            
            # Truncate to full windows
            group = group.iloc[:n_windows * SAMPLES_PER_WINDOW]
            
            # Reshape: (n_windows, SAMPLES_PER_WINDOW, features)
            anglez_windows = group['norm_anglez'].values.reshape(-1, SAMPLES_PER_WINDOW)
            enmo_windows = group['norm_enmo'].values.reshape(-1, SAMPLES_PER_WINDOW)
            
            # Create a DataFrame for windows
            win_df = pd.DataFrame({
                'series_id': [series_id] * n_windows,
                'window_idx': range(n_windows),
                'anglez_window': list(anglez_windows),
                'enmo_window': list(enmo_windows)
            })
            results.append(win_df)
            
        return pd.concat(results, ignore_index=True)

    def inject_noise(self, df, noise_type='gaussian', level=0.1):
        """Injects noise into the feature windows."""
        print(f"Injecting {noise_type} noise...")
        
        def add_noise(arr):
            arr = np.array(arr)
            if noise_type == 'gaussian':
                noise = np.random.normal(0, level, arr.shape)
            elif noise_type == 'laplacian':
                noise = np.random.laplace(0, level, arr.shape)
            return (arr + noise).tolist()
            
        noisy_df = df.copy()
        noisy_df['anglez_window'] = noisy_df['anglez_window'].apply(add_noise)
        noisy_df['enmo_window'] = noisy_df['enmo_window'].apply(add_noise)
        return noisy_df

    def save_data(self, df, name):
        """Saves dataframe to parquet."""
        path = os.path.join(PROCESSED_DIR, name)
        os.makedirs(path, exist_ok=True)
        file_path = os.path.join(path, "data.parquet")
        print(f"Saving {name} to {file_path}...")
        df.to_parquet(file_path)

    def process_pipeline(self):
        try:
            # 1. Load
            df = self.load_data()
            
            # 2. Normalize
            df = self.normalize_signals(df)
            
            # 3. Segment (Baseline)
            baseline_df = self.segment_windows(df)
            self.save_data(baseline_df, "baseline")
            
            # 4. Noise Injection
            # Gaussian
            gauss_df = self.inject_noise(baseline_df, 'gaussian')
            self.save_data(gauss_df, "noisy_gaussian")
            
            # Laplacian
            lap_df = self.inject_noise(baseline_df, 'laplacian')
            self.save_data(lap_df, "noisy_laplacian")
            
            print("Pipeline Completed Successfully (Pandas Backend).")
            
        except Exception as e:
            print(f"Pipeline Failed: {str(e)}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    processor = QVFSDataProcessor()
    processor.process_pipeline()
