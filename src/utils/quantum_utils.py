import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, state_fidelity, Statevector
from qiskit_aer import AerSimulator
from typing import Optional

def calculate_fidelity(target_unitary: np.ndarray, current_circuit: QuantumCircuit) -> float:
    """
    Calculate the state fidelity between the target unitary and the current circuit.
    Assumes starting from the zero state |0...0>.
    """
    num_qubits = current_circuit.num_qubits
    initial_state = Statevector.from_label('0' * num_qubits)
    
    # Target state: U_target |0>
    target_state = initial_state.evolve(Operator(target_unitary))
    
    # Current state: U_current |0>
    current_state = Statevector.from_instruction(current_circuit)
    
    return state_fidelity(target_state, current_state)

def get_unitary(circuit: QuantumCircuit) -> np.ndarray:
    """Extract the unitary matrix from a Qiskit circuit."""
    backend = AerSimulator(method='unitary')
    new_circ = circuit.copy()
    new_circ.save_unitary()
    result = backend.run(new_circ).result()
    return result.get_unitary().data

def generate_random_unitary(num_qubits: int, seed: Optional[int] = None) -> np.ndarray:
    """Generate a random unitary matrix for a given number of qubits."""
    if seed is not None:
        np.random.seed(seed)
    from qiskit.quantum_info import random_unitary
    return random_unitary(2**num_qubits, seed=seed).data
