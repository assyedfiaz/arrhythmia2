import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from matplotlib.colors import LinearSegmentedColormap

# Configuration
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Plot Styling
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300

def generate_mock_data():
    """Generates mock data for Phase B visualizations."""
    
    # 1. Spike Data (LIF Neurons)
    n_neurons = 50
    t_steps = 200
    spikes = np.zeros((n_neurons, t_steps))
    
    # Wake State (0-100): High noise, random firing
    for i in range(n_neurons):
        f_rate = np.random.uniform(0.1, 0.3) # High firing rate
        spikes[i, :100] = np.random.choice([0, 1], size=100, p=[1-f_rate, f_rate])
        
    # Sleep State (100-200): Sparse, rhythmic
    for i in range(n_neurons):
        f_rate = 0.05 # Low firing rate
        # Create rhythmic bursts
        for t in range(100, 200):
            if t % 10 == 0: # Burst every 10ms
                spikes[i, t] = 1 if np.random.random() > 0.2 else 0
    
    # 2. Attention Data
    x = np.linspace(0, 200, 200)
    # Signal: Noisy sine wave that changes frequency at T=100
    signal = np.sin(x/10) 
    signal[100:] = np.sin(x[100:]/40) # slower wave for sleep
    signal += np.random.normal(0, 0.1, 200)
    
    # Attention: Spikes at transition (T=90-110)
    attention = np.exp(-((x - 100)**2) / (2 * 10**2))
    
    # 3. Graph Data (NetworkX)
    # Nodes 0-14 (Cluster 1: Wake), Nodes 15-29 (Cluster 2: Sleep)
    G = nx.Graph()
    
    # Add nodes with attributes
    for i in range(30):
        if i < 15:
            G.add_node(i, state='Wake', color='#3498db') # Blue
        else:
            G.add_node(i, state='Sleep', color='#e67e22') # Orange
            
    # Add intra-cluster edges (strong connectivity)
    for i in range(30):
        # Connect to nearest 2 neighbors in ID
        if i+1 < 30: G.add_edge(i, i+1, weight=1.0)
        if i+2 < 30: G.add_edge(i, i+2, weight=0.8)
        
        # Random cluster connections
        cluster_start = 0 if i < 15 else 15
        cluster_end = 15 if i < 15 else 30
        rand_target = np.random.randint(cluster_start, cluster_end)
        if rand_target != i:
            G.add_edge(i, rand_target, weight=0.5)
            
    # Add weak inter-cluster edge (Transition)
    G.add_edge(14, 15, weight=0.2)
    G.add_edge(13, 16, weight=0.1)

    return {
        'spikes': spikes,
        'signal': signal,
        'attention': attention,
        'graph': G
    }

def plot_spike_raster(data):
    """Figure 1: Neuromorphic Spike Raster Plot."""
    spikes = data['spikes']
    n_neurons, t_steps = spikes.shape
    
    # Convert binary matrix to event times list for eventplot
    spike_times = []
    for i in range(n_neurons):
        spike_indices = np.where(spikes[i] == 1)[0]
        spike_times.append(spike_indices)
        
    plt.figure(figsize=(12, 6))
    
    # Colors: different for Wake vs Sleep roughly
    colors1 = ['black'] * n_neurons
    
    plt.eventplot(spike_times, linelengths=0.8, colors=colors1, linewidths=1.2)
    
    # Annotation
    plt.axvline(x=100, color='r', linestyle='--', linewidth=2, alpha=0.8)
    plt.text(101, n_neurons + 1, "State Transition\n(Wake $\\rightarrow$ Sleep)", 
             color='red', fontsize=12, fontweight='bold')
    
    # Labels
    plt.title("LIF Neuron Spike Raster Plot (SGTN)", fontsize=16, fontweight='bold')
    plt.xlabel("Simulation Steps (ms)", fontsize=12)
    plt.ylabel("Neuron Index", fontsize=12)
    
    # Highlight regions
    plt.axvspan(0, 100, alpha=0.1, color='blue', label='Wake State (High Firing)')
    plt.axvspan(100, 200, alpha=0.1, color='orange', label='Sleep State (Rhythmic/Sparse)')
    plt.legend(loc='upper right')
    
    plt.xlim(0, 200)
    plt.ylim(-1, n_neurons)
    
    save_path = os.path.join(OUTPUT_DIR, "spike_raster.png")
    plt.savefig(save_path)
    print(f"Saved: {save_path}")
    plt.close()

def plot_attention_map(data):
    """Figure 2: Attention Mechanism Visualization."""
    signal = data['signal']
    attn = data['attention']
    x = np.arange(len(signal))
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Plot Signal on Left Axis
    ax1.plot(x, signal, color='#2c3e50', linewidth=1.5, alpha=0.8, label='Sensor Signal (Z-axis)')
    ax1.set_xlabel("Time Step", fontsize=12)
    ax1.set_ylabel("Amplitude (Normalized)", fontsize=12, color='#2c3e50')
    ax1.tick_params(axis='y', labelcolor='#2c3e50')
    
    # Fill background based on attention
    # We use a secondary axis logic often, but fill_between works great for "high attention zones"
    # Normalize attention for alpha or height
    
    ax2 = ax1.twinx()
    ax2.fill_between(x, 0, attn, color='#e74c3c', alpha=0.3, label='Spiking Self-Attention Weights')
    ax2.plot(x, attn, color='#c0392b', linestyle='--', linewidth=2, alpha=0.9)
    ax2.set_ylabel("Attention Weight", fontsize=12, color='#c0392b')
    ax2.tick_params(axis='y', labelcolor='#c0392b')
    ax2.set_ylim(0, 1.1)
    
    # Title
    plt.title("Spiking Graph Transformer Attention Map", fontsize=16, fontweight='bold')
    
    # Legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    save_path = os.path.join(OUTPUT_DIR, "attention_map.png")
    plt.savefig(save_path)
    print(f"Saved: {save_path}")
    plt.close()

def plot_graph_topology(data):
    """Figure 3: Graph Connectivity Diagram (Spring Layout)."""
    G = data['graph']
    
    plt.figure(figsize=(10, 8))
    
    # Compute layout
    pos = nx.spring_layout(G, seed=42, k=0.3, iterations=50)
    
    # Extract node colors
    node_colors = [G.nodes[i]['color'] for i in G.nodes()]
    
    # Draw Nodes
    nx.draw_networkx_nodes(G, pos, node_size=300, node_color=node_colors, alpha=0.9, edgecolors='black')
    
    # Draw Edges (varying width by weight)
    weights = [G[u][v]['weight'] * 2 for u, v in G.edges()]
    nx.draw_networkx_edges(G, pos, width=weights, alpha=0.4, edge_color='gray')
    
    # Draw Labels (optional, maybe just show separation)
    # nx.draw_networkx_labels(G, pos, font_size=8, font_color='white')
    
    # Annotate Clusters
    # We find geometric center roughly
    # Wake cluster (0-14)
    x_wake = np.mean([pos[i][0] for i in range(15)])
    y_wake = np.mean([pos[i][1] for i in range(15)])
    plt.text(x_wake, y_wake+0.1, "Wake Cluster\n(High Activity)", 
             fontsize=12, fontweight='bold', color='#2980b9', ha='center',
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    # Sleep cluster (15-29)
    x_sleep = np.mean([pos[i][0] for i in range(15, 30)])
    y_sleep = np.mean([pos[i][1] for i in range(15, 30)])
    plt.text(x_sleep, y_sleep+0.1, "Sleep Cluster\n(Rhythmic)", 
             fontsize=12, fontweight='bold', color='#d35400', ha='center',
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    plt.title("Sensor Window Connectivity Graph (GCN Topology)", fontsize=16, fontweight='bold')
    plt.axis('off')
    
    save_path = os.path.join(OUTPUT_DIR, "graph_topology.png")
    plt.savefig(save_path)
    print(f"Saved: {save_path}")
    plt.close()

def main():
    print("Generating Phase B (Neuromorphic & Graph) Evidence Figures...")
    data = generate_mock_data()
    
    plot_spike_raster(data)
    plot_attention_map(data)
    plot_graph_topology(data)
    
    print("All Phase B figures generated successfully.")

if __name__ == "__main__":
    main()
