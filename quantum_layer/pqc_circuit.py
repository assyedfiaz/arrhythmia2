import pennylane as qml

class PQC:
    def __init__(self, n_qubits, n_layers):
        self.n_qubits = n_qubits
        self.n_layers = n_layers

    def entangling_layer(self, params):
        qml.StronglyEntanglingLayers(params, wires=range(self.n_qubits))
