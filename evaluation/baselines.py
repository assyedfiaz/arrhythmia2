import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# 1. Random Forest Wrapper
class RandomForestBaseline:
    def __init__(self, n_estimators=100):
        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        
    def fit(self, X_train, y_train):
        # Flatten time-series for RF: (B, T, F) -> (B, T*F)
        B, T, F = X_train.shape
        X_flat = X_train.reshape(B, -1)
        self.model.fit(X_flat, y_train)
        
    def predict(self, X_test):
        B, T, F = X_test.shape
        X_flat = X_test.reshape(B, -1)
        return self.model.predict(X_flat)

# 2. 1D-CNN (Standard Time-Series)
class CNN1D(nn.Module):
    def __init__(self, in_channels, num_classes=3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool1d(2)
        self.flat = nn.Flatten()
        # Assume input window size 60 -> pooled to 30
        self.fc = nn.Linear(64 * 30, num_classes)
        
    def forward(self, x):
        # Input x: (B, T, F) -> Permute to (B, F, T) for Conv1d
        x = x.permute(0, 2, 1)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.flat(x)
        return self.fc(x)

# 3. Bi-LSTM
class BiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, num_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        
    def forward(self, x):
        # x: (B, T, F)
        out, _ = self.lstm(x)
        # Take last time step from both directions
        out = out[:, -1, :]
        return self.fc(out)

# 4. DeepSleepNet (Simplified: CNN + LSTM)
class DeepSleepNet(nn.Module):
    def __init__(self, in_channels, num_classes=3):
        super().__init__()
        # Small-filter CNN
        self.conv = nn.Conv1d(in_channels, 64, kernel_size=5, padding=2)
        self.lstm = nn.LSTM(64, 64, batch_first=True, bidirectional=False)
        self.fc = nn.Linear(64, num_classes)
        
    def forward(self, x):
        x = x.permute(0, 2, 1) # (B, F, T)
        x = torch.relu(self.conv(x))
        x = x.permute(0, 2, 1) # Back to (B, T, F) for LSTM
        out, _ = self.lstm(x)
        out = out[:, -1, :] # Last state
        return self.fc(out)

# 5. TA-GCN (Temporal Attention Graph Convolution)
# Placeholder for the previous SOTA reference implementation
class TAGCN(nn.Module):
    def __init__(self, in_channels, hidden=64, num_classes=3):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.gcn1 = GCNConv(in_channels, hidden)
        self.gcn2 = GCNConv(hidden, hidden)
        self.fc = nn.Linear(hidden, num_classes)
        
    def forward(self, x, edge_index):
        # Assume x has been flattened or node-embedded prior if running as strict baseline
        # For simplicity here, we treat batch items individually or use provided edge_index
        # Just a dummy GCN pass
        x = torch.relu(self.gcn1(x, edge_index))
        x = torch.relu(self.gcn2(x, edge_index))
        # Global pooling (e.g., mean) usually happens here
        return self.fc(x)
