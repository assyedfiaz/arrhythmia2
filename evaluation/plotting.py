import matplotlib.pyplot as plt
import seaborn as sns

def plot_quantum_heatmap(correlation_matrix):
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True)
    plt.title("Quantum Correlation Heatmap")
    plt.savefig("quantum_heatmap.png")

def plot_spike_raster(spike_data):
    plt.eventplot(spike_data)
    plt.title("Spike Raster Plot")
    plt.savefig("spike_raster.png")

def plot_noise_robustness(decay_curves):
    plt.plot(decay_curves)
    plt.title("Noise-Robustness Decay Curves")
    plt.savefig("noise_decay.png")
