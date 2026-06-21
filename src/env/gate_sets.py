from typing import List, Dict, Any
import numpy as np

def get_universal_gate_set(num_qubits: int) -> List[Dict[str, Any]]:
    """
    Returns a discrete gate set for the RL agent.
    Includes RX, RY, RZ with fixed angles and CNOT.
    """
    gate_set = []
    angles = [np.pi/2, np.pi/4]
    
    # Single qubit gates
    for q in range(num_qubits):
        for angle in angles:
            gate_set.append({'name': 'rx', 'qubits': [q], 'params': [angle]})
            gate_set.append({'name': 'rx', 'qubits': [q], 'params': [-angle]})
            gate_set.append({'name': 'ry', 'qubits': [q], 'params': [angle]})
            gate_set.append({'name': 'ry', 'qubits': [q], 'params': [-angle]})
            gate_set.append({'name': 'rz', 'qubits': [q], 'params': [angle]})
            gate_set.append({'name': 'rz', 'qubits': [q], 'params': [-angle]})
        gate_set.append({'name': 'h', 'qubits': [q]})
        gate_set.append({'name': 't', 'qubits': [q]})
        gate_set.append({'name': 'tdg', 'qubits': [q]})

    # Two qubit gates (CNOT)
    if num_qubits > 1:
        for i in range(num_qubits):
            for j in range(num_qubits):
                if i != j:
                    gate_set.append({'name': 'cx', 'qubits': [i, j]})
                    
    return gate_set
