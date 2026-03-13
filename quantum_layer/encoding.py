import pennylane as qml
import numpy as np

class QuantumEncoder:
    def __init__(self, n_qubits):
        self.n_qubits = n_qubits

    def angle_encoding(self, features):
        qml.AngleEmbedding(features, wires=range(self.n_qubits), rotation='Y')
