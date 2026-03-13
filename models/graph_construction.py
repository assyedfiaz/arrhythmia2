import torch
from torch_geometric.data import Data

class GraphConstructor:
    def __init__(self, k_neighbors=5):
        self.k = k_neighbors

    def build_graph(self, window_data):
        # Convert sensor window to graph
        # Nodes = sensors/time-points
        # Edges = correlation/distance
        x = torch.tensor(window_data, dtype=torch.float)
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long) # Dummy
        return Data(x=x, edge_index=edge_index)
