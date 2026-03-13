import torch
import torch.nn as nn
import pennylane as qml
import numpy as np

class QuantumVariationalSelector(nn.Module):
    """
    Phase 2: Quantum Variational Feature Selector (QVFS).
    
    This module uses a Variational Quantum Circuit (VQC) to select simple yet informative features
    from the high-dimensional sensor data. It utilizes PennyLane for quantum simulation and
    PyTorch for differentiable optimization.
    """
    
    def __init__(self, n_features, n_layers=2, n_qubits=None):
        """
        Initialize the QVFS module.
        
        Args:
            n_features (int): Number of input features (sensor axes/windows).
            n_layers (int): Number of entangling layers in the PQC.
            n_qubits (int): Number of qubits. Defaults to n_features (1 qubit per feature).
        """
        super().__init__()
        
        self.n_features = n_features
        self.n_qubits = n_qubits if n_qubits else n_features
        self.n_layers = n_layers
        
        # Quantum Device
        # 'default.qubit' is a simple state-vector simulator.
        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        
        # Learnable Weights:
        # 1. Feature Importance Weights: Scales input data before encoding.
        #    If weight -> 0, the feature encodes to angle 0 (Identity state), effectively discarded.
        #    Initialized to 1.0 to start with all features active.
        self.feature_weights = nn.Parameter(torch.ones(self.n_features))
        
        # 2. Ansatz Parameters: Weights for the rotation gates in the Variational Layers.
        #    Shape: (n_layers, n_qubits, 3) for Rot(phi, theta, omega)
        self.q_params = nn.Parameter(torch.randn(self.n_layers, self.n_qubits, 3))
        
        # Initialize the QNode
        self.q_node = qml.QNode(self._circuit, self.dev, interface="torch", diff_method="backprop")

    def _circuit(self, inputs, feature_weights, q_params):
        """
        The Quantum Circuit implementation.
        """
        # Module 2.1: Encoding
        # We use a trainable scaling factor (feature_weights) to perform Feature Selection.
        # x' = w * x. If w is small, x' is small, minimizing the rotation encoding.
        scaled_inputs = inputs * feature_weights
        
        # Map classical data to Hilbert space using Angle Encoding (Rotation around Y or X)
        # We use Rotation 'Y' as it works well for real-valued amplitudes.
        qml.AngleEmbedding(scaled_inputs, wires=range(self.n_qubits), rotation='Y')
        
        # Module 2.2: Variational Layers (Ansatz)
        # Apply layers of entanglement and rotation
        for l in range(self.n_layers):
            # A. Entangling Layers
            # CNOT gates create quantum correlations (entanglement) between wires.
            # This captures the "hidden relationships" between different sensor axes (e.g., X and Y).
            # We use a ring topology (0->1, 1->2, ... last->0).
            for i in range(self.n_qubits):
                qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
            
            # B. Parameterized Rotations
            # Arbitrary single-qubit rotations allow the circuit to explore the full Hilbert space.
            # These are the "weights" the Neural Network optimizes to separate classes.
            for i in range(self.n_qubits):
                # q_params[l, i] contains [phi, theta, omega]
                theta = q_params[l, i]
                qml.Rot(theta[0], theta[1], theta[2], wires=i)
        
        # Measurement
        # We measure the expectation value of Pauli Z on the first qubit (or all).
        # For simplicity in binary classification (Sleep vs Wake), measuring Qubit 0 is standard.
        return qml.expval(qml.PauliZ(0))

    def forward(self, inputs):
        """
        Forward pass of the PQC.
        
        Args:
            inputs (Tensor): Batch of input feature vectors.
            
        Returns:
            Tensor: Quantum circuit execution results (Expectation values).
        """
        # PyTorch requires unwrapping the QNode for batch processing usually,
        # but modern PennyLane supports batching if inputs have an extra dimension.
        # If batching fails, we might map over the batch.
        
        # Depending on pennylane version/config, map might be safer for complex circuits.
        # However, AngleEmbedding supports batching.
        return self.q_node(inputs, self.feature_weights, self.q_params)

    def calculate_cost(self, output, target, lambda_l1=0.01):
        """
        Custom Cost Function balancing Relevance and Redundancy.
        
        Args:
            output (Tensor): Model predictions (expectations).
            target (Tensor): True labels.
            lambda_l1 (float): Regularization strength for feature selection.
            
        Returns:
            Tensor: scalar loss value.
        """
        # 1. Relevance: Maximize correlation / Minimize Classification Error
        # Assuming binary classification (0 or 1), appropriate for CrossEntropy or MSE.
        # Since output is ExpVal(-1 to 1), map to prob or use MSE against labels (-1, 1).
        
        # If targets are 0/1, map output (-1 to 1) to (0 to 1) via Sigmoid or linear scaling
        # sigmoid(output) is common.
        loss_relevance = nn.MSELoss()(output, target)
        
        # 2. Redundancy/Sparsity Penalty (L1 Regularization)
        # We penalize the absolute magnitude of the Feature Weights.
        # This forces the model to drive irrelevant feature weights to zero.
        loss_sparsity = torch.norm(self.feature_weights, p=1)
        
        total_cost = loss_relevance + (lambda_l1 * loss_sparsity)
        return total_cost

    def get_selected_features(self, threshold=0.1):
        """
        Analyzes optimized weights to return selected features.
        
        Args:
            threshold (float): Magnitude threshold to consider a feature 'selected'.
            
        Returns:
            list: Indices of selected features.
            Tensor: The optimized feature weights.
        """
        with torch.no_grad():
            weights = self.feature_weights.abs()
            selected_indices = (weights > threshold).nonzero(as_tuple=True)[0].tolist()
            
        return selected_indices, weights
