import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool, knn_graph
from torch_geometric.utils import to_undirected
from spikingjelly.activation_based import neuron, functional, surrogate, layer

def build_temporal_graph(feature_tensor, k_neighbors=5):
    """
    Constructs a graph where nodes are time-windows.
    Edges are both Temporal (t -> t+1) and Spatial (k-NN based on feature similarity).
    
    Args:
        feature_tensor (Tensor): Shape (num_windows, num_features)
        k_neighbors (int): Number of neighbors for spatial edges.
        
    Returns:
        Data: PyG Data object with x and edge_index.
    """
    num_nodes = feature_tensor.shape[0]
    device = feature_tensor.device
    
    # Manually compute KNN graph to avoid torch-cluster dependency
    # Compute pairwise cosine similarity
    # Normalize features
    x_norm = feature_tensor / feature_tensor.norm(dim=1)[:, None]
    sim_matrix = torch.mm(x_norm, x_norm.t())
    
    # Get top k neighbors (excluding self loop which is usually index 0 in sorted)
    # torch.topk returns values, indices
    _, indices = torch.topk(sim_matrix, k=k_neighbors + 1, dim=1)
    
    # Exclude self (first column usually if distance is 0, here similarity is 1)
    # This assumes node itself is always in topk.
    neighbor_indices = indices[:, 1:] # (N, k)
    
    source_nodes = torch.arange(num_nodes, device=device).view(-1, 1).expand(-1, k_neighbors)
    target_nodes = neighbor_indices
    
    edge_index_spatial = torch.stack([source_nodes.reshape(-1), target_nodes.reshape(-1)], dim=0)
    
    # 2. Temporal Edges (Sequential)
    # Connect i -> i+1
    source_nodes = torch.arange(0, num_nodes - 1, dtype=torch.long, device=device)
    target_nodes = torch.arange(1, num_nodes, dtype=torch.long, device=device)
    edge_index_temporal = torch.stack([source_nodes, target_nodes], dim=0)
    
    # Combine edges
    edge_index = torch.cat([edge_index_spatial, edge_index_temporal], dim=1)
    
    # Remove duplicates if any
    edge_index = torch.unique(edge_index, dim=1)
    
    return Data(x=feature_tensor, edge_index=edge_index)

class SpikingSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # Spiking Projections
        self.q_proj = layer.Linear(embed_dim, embed_dim)
        self.k_proj = layer.Linear(embed_dim, embed_dim)
        self.v_proj = layer.Linear(embed_dim, embed_dim)
        self.out_proj = layer.Linear(embed_dim, embed_dim)
        
        # Neurons for attention scores and output
        # Using ATan surrogate for backprop compatibility
        self.attn_lif = neuron.LIFNode(tau=2.0, detach_reset=True, surrogate_function=surrogate.ATan())
        self.out_lif = neuron.LIFNode(tau=2.0, detach_reset=True, surrogate_function=surrogate.ATan())

    def forward(self, x):
        # x shape: (N, embed_dim) where N is number of nodes
        N, D = x.shape
        
        # 1. Project Q, K, V
        # These are standard linear layers, but acting on spike inputs (0s and 1s)
        q = self.q_proj(x).view(N, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(N, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(N, self.num_heads, self.head_dim)
        
        # 2. Compute Spiking Attention Score
        # (N, Heads, Dim) * (N, Heads, Dim) -> Need (Heads, N, N) affinity
        # Transpose for matmul: (Heads, N, Dim)
        q = q.transpose(0, 1) # (H, N, d)
        k = k.transpose(0, 1) # (H, N, d)
        v = v.transpose(0, 1) # (H, N, d)
        
        # Scaled Dot-Product
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5) # (H, N, N)
        
        # Pass scores through LIF to get Sparse Binary Attention Map
        # We process the raw scores as "current" input to the LIF neuron
        # Note: In a real SNN simulation, this LIF accumulates over time steps. 
        # Here we are inside a single timestep forward pass.
        attn_mask = self.attn_lif(attn_scores) # Spikes (0 or 1)
        
        # 3. Apply Attention
        # (H, N, N) * (H, N, d) -> (H, N, d)
        out = torch.matmul(attn_mask, v)
        
        # 4. Recombine Heads
        out = out.transpose(0, 1).contiguous().view(N, D)
        
        # 5. Output Projection
        out = self.out_proj(out)
        out = self.out_lif(out) # Final spikes for this block
        
        return out

class SpikingGraphTransformer(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes=3, time_steps=4):
        super().__init__()
        self.time_steps = time_steps
        
        # 1. Spiking Embedding
        # Converts continuous sensor features to spikes
        self.embedding = layer.Linear(in_channels, hidden_channels)
        self.embed_lif = neuron.LIFNode(tau=2.0, detach_reset=True, surrogate_function=surrogate.ATan())
        
        # 2. Graph Convolution (Spatial Aggregation)
        # We use GAT (Graph Attention Network) compatible with our graph structure
        self.gat = GATConv(hidden_channels, hidden_channels, heads=1)
        self.gat_lif = neuron.LIFNode(tau=2.0, detach_reset=True, surrogate_function=surrogate.ATan())
        
        # 3. Spiking Self-Attention (Global/Long-range)
        self.ssa = SpikingSelfAttention(hidden_channels, num_heads=4)
        
        # 4. Classifier Head
        self.classifier = layer.Linear(hidden_channels, num_classes)
        # No LIF here, we aggregate membrane potentials or spike counts over T

    def forward(self, x, edge_index):
        """
        Args:
            x (Tensor): Node features (Num_Nodes, In_Features)
            edge_index (Tensor): Graph connectivity (2, Num_Edges)
        """
        # Initialize output accumulator for classification
        # We will sum the outputs over T time steps
        output_sum = 0
        
        # Functional call to reset neuron states at start of simulation
        functional.reset_net(self)
        
        # Time-Step Simulation
        for t in range(self.time_steps):
            # A. Embedding: Continuous -> Spikes
            emb = self.embedding(x) # (N, Hidden) - Input current
            spikes = self.embed_lif(emb) # (N, Hidden) - Output spikes
            
            # B. Graph Convolution
            # Pass spikes through GAT. GAT aggregates neighbor spikes.
            # Note: GATConv expects float inputs, spikes are float{0.0, 1.0}
            gat_out = self.gat(spikes, edge_index)
            gat_spikes = self.gat_lif(gat_out)
            
            # C. Spiking Self-Attention
            ssa_spikes = self.ssa(gat_spikes + spikes) # Residual connection logic
            
            # D. Classification
            # We accumulate the raw output (membrane potential proxy) or use a readout
            # Here we just sum the linear output before any activation
            
            # Global Pooling: (Batch*Nodes, Hidden) -> (Batch, Hidden)
            # SGTN should classify the *Window Graph* as a whole, not individual nodes.
            # Assuming edge_index was batch-wise, x.batch tells us which graph each node belongs to.
            # Check if using PyG Batch object
            if hasattr(x, 'batch'):
                 pooled_spikes = global_mean_pool(ssa_spikes, x.batch)
            else:
                 # Fallback if single graph (not likely in training, but good practice)
                 pooled_spikes = ssa_spikes.mean(dim=0, keepdim=True)
                 
            out = self.classifier(pooled_spikes)
            output_sum += out
            
        # Average over time steps to get logits
        logits = output_sum / self.time_steps
        
        return logits, F.softmax(logits, dim=1)
