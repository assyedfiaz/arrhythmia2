import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron

class LIFNeuronLayer(nn.Module):
    def __init__(self, tau=2.0):
        super().__init__()
        self.lif = neuron.LIFNode(tau=tau)

    def forward(self, x):
        return self.lif(x)
