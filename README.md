# QVFS-SGTN: Quantum Variational Feature Selector - Spiking Graph Transformer Network

## Overview
**QVFS-SGTN** is a novel research framework designed for **Child Behavioral Detection** (specifically sleep state detection). It integrates:
1.  **Quantum Machine Learning (QVFS)**: A Variational Quantum Circuit to select robust, non-redundant sensor features using entanglement.
2.  **Neuromorphic Computing (SGTN)**: A Spiking Graph Transformer Network that models temporal dependencies using energy-efficient Leaky Integrate-and-Fire (LIF) neurons and Graph Attention.

This framework is robust to noise (Gaussian/Laplacian) and specifically optimized for detecting transitions in high-frequency accelerometer data.

---

## Project Structure

```plaintext
QVFS-SGTN/
├── data_ingestion.py               # Download Kaggle data (requires API key)
├── create_mock_data.py             # Generate synthetic data for testing
├── main.py                         # Master script: Data Load -> Train -> Eval
├── config.yaml                     # Hyperparameters (Window sizes, Qubits)
├── requirements.txt                # Python dependencies
├── setup_winutils.py               # Helper for Spark on Windows
│
├── data_pipeline/                  # Phase 1: Data Engineering
│   ├── spark_processor.py          # Window segmentation & Noise Injection
│   └── preprocessing/              # Signal cleaning utilities
│
├── quantum_layer/                  # Phase 2: Quantum Feature Selection
│   └── qvfs.py                     # PennyLane PQC & Cost Function
│
├── models/                         # Phase 3: Spiking Graph Transformer
│   └── sgtn.py                     # SGTN Architecture (PyG + SpikingJelly)
│
├── evaluation/                     # Phase 4: Benchmarking
│   ├── basic_baselines.py          # RF, CNN, LSTM implementations
│   ├── metrics.py                  # Trainer & Metric Calc
│   └── visualizer.py               # Noise Robustness Plots specific to training
│
└── src/visualization/              # Paper-Ready Figure Generation
    ├── plot_phase_a_evidence.py    # Fig 1-3: Quantum Heatmaps & Convergence
    ├── plot_phase_b_evidence.py    # Fig 4-6: Spike Raster, Attention, Graph Topology
    └── plot_comprehensive_metrics.py # Fig 7-12: ROC, PR Curves, Confusion Matrices
```

---

## Installation

1.  **Environment Setup**:
    Ensure you have Python 3.8+ installed.
    ```bash
    pip install -r requirements.txt
    ```

2.  **External Dependencies (Windows)**:
    If using the PySpark components (optional), you may need Java and Hadoop binaries.
    ```bash
    python setup_winutils.py
    ```

---

## Usage Guide

### 1. Data Setup
You have two options for data:

*   **Option A: Real Data (Kaggle)**
    1.  Place your `kaggle.json` key in the project root.
    2.  Run:
        ```bash
        python data_ingestion.py
        ```

*   **Option B: Mock Data (Fast Test)**
    If you don't have Kaggle access or want to verify the pipeline quickly:
    ```bash
    python create_mock_data.py
    ```

### 2. Run the Data Pipeline
Process the raw data into windowed features (Baseline) and generate noise-injected versions (Gaussian/Laplacian) for robustness testing:
```bash
python "data_pipeline/spark_processor.py"
```

### 3. Train & Evaluate (End-to-End)
Run the master script to train the **SGTN** and baseline models (DeepSleepNet), and evaluate them:
```bash
python main.py
```
*   This trains models on the processed data.
*   Prints accuracy, F1-score, and AUC.
*   Generates the *Noise Robustness Decay Curve*.

### 4. Generate Research Paper Figures
Run the visualization scripts to generate high-resolution figures for your paper (`reports/figures/`):

*   **Phase A (Quantum Evidence)**: Heatmaps & Convergence
    ```bash
    python src/visualization/plot_phase_a_evidence.py
    ```
*   **Phase B (Neuromorphic Evidence)**: Spike Rasters & Graph Topology
    ```bash
    python src/visualization/plot_phase_b_evidence.py
    ```
*   **Comprehensive Metrics**: Confusion Matrices, ROC, PR Curves, Comparison Table
    ```bash
    python src/visualization/plot_comprehensive_metrics.py
    ```

---

## Dataset
*   **Source**: [Child Mind Institute - Detect Sleep States](https://www.kaggle.com/competitions/child-mind-institute-detect-sleep-states)
*   **Features**: Accelerometer (X, Y, Z), AngleZ, ENMO.
*   **Classes**: Sleep (0), Awake (1), Transition (2).

---

## Citation
If you use this framework in your research, please cite:
> QVFS-SGTN: A Quantum-Post-Neuromorphic Framework for Child Behavioral Detection.
