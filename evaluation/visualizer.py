import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc

PLOTS_DIR = "plots"

def plot_noise_robustness_curve(results):
    """
    Figure A: Noise-Robustness Decay Curve.
    Args:
        results (dict): {
            'SGTN': {'0.0': 0.95, '0.1': 0.92, ...},
            'DeepSleepNet': {'0.0': 0.90, '0.1': 0.82, ...}
        }
    """
    plt.figure(figsize=(10, 6))
    
    markers = ['o', 's', '^', 'D', 'x']
    
    for i, (model_name, scores) in enumerate(results.items()):
        noise_levels = sorted(scores.keys(), key=lambda x: float(x))
        accuracies = [scores[lvl] for lvl in noise_levels]
        
        plt.plot(noise_levels, accuracies, marker=markers[i % len(markers)], 
                 linewidth=2, label=model_name)

    plt.title("Noise Robustness Decay (Gaussian/Laplacian)", fontsize=14, fontweight='bold')
    plt.xlabel("Noise Intensity ($\sigma$)", fontsize=12)
    plt.ylabel("Accuracy Score", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(0.5, 1.0)
    
    plt.savefig(f"{PLOTS_DIR}/figA_robustness_curve.png", dpi=300)
    plt.close()

def plot_spike_raster(spike_data_tensor, sample_idx=0):
    """
    Figure B: Spike Raster Plot.
    Args:
        spike_data_tensor: Tensor of shape (Time_Steps, Batch, Neurons)
    """
    # Extract spikes for one sample: (T, N)
    spikes = spike_data_tensor[:, sample_idx, :].cpu().numpy()
    time_steps, n_neurons = spikes.shape
    
    plt.figure(figsize=(10, 4))
    
    # Create scatter points (t, neuron_idx)
    t_indices, n_indices = np.where(spikes > 0)
    
    plt.scatter(t_indices, n_indices, s=20, c='black', marker='|')
    
    plt.title(f"Spike Raster Plot (Layer LIF) - Sample {sample_idx}", fontsize=14)
    plt.xlabel("Time Step (T)", fontsize=12)
    plt.ylabel("Neuron Index", fontsize=12)
    plt.xlim(-0.5, time_steps - 0.5)
    plt.yticks([]) # Hide neuron large indices
    
    plt.savefig(f"{PLOTS_DIR}/figB_spike_raster.png", dpi=300)
    plt.close()

def plot_quantum_heatmap(quantum_weights, classical_corr):
    """
    Figure C: Quantum vs Classical Correlation Heatmap.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Classical
    sns.heatmap(classical_corr, ax=ax1, cmap='coolwarm', annot=True, fmt=".2f")
    ax1.set_title("Classical Pearson Correlation")
    
    # Quantum (Weights Matrix or Derived Affinity)
    # If weights are (N_Feat), construct diagonal or interaction matrix
    # Here we assume quantum_weights is passed as a square matrix for visualization
    sns.heatmap(quantum_weights, ax=ax2, cmap='viridis', annot=True, fmt=".2f")
    ax2.set_title("Quantum Feature Importance (Weights)")
    
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/figC_quantum_heatmap.png", dpi=300)
    plt.close()

def plot_confusion_roc(y_true, y_probs, labels=['Sleep', 'Wake', 'Transition']):
    """
    Figure D: Confusion Matrix and ROC Curve.
    """
    y_pred = np.argmax(y_probs, axis=1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 1. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax1)
    ax1.set_title("Confusion Matrix")
    ax1.set_ylabel('True')
    ax1.set_xlabel('Predicted')
    
    # 2. ROC Curve (One-vs-Rest)
    # Binarize labels is complex for strict loop, simplifying:
    # We plot curve for Class 0 (Sleep) vs Rest
    fpr, tpr, _ = roc_curve(y_true == 0, y_probs[:, 0])
    auc_score = auc(fpr, tpr)
    
    ax2.plot(fpr, tpr, label=f'Sleep vs Rest (AUC = {auc_score:.2f})', linewidth=2)
    ax2.plot([0, 1], [0, 1], 'k--')
    ax2.set_title("ROC Curve")
    ax2.legend()
    
    plt.savefig(f"{PLOTS_DIR}/figD_confusion_roc.png", dpi=300)
    plt.close()
