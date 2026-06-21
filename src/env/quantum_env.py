import gymnasium as gym
from gymnasium import spaces
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, state_fidelity, Statevector
from typing import Dict, List, Tuple, Any, Optional
import logging

class QuantumCompilationEnv(gym.Env):
    """
    Custom Gymnasium environment for quantum circuit compilation.
    The agent selects gates to approximate a target unitary.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        target_unitary: np.ndarray,
        num_qubits: int,
        gate_set: List[Dict[str, Any]],
        max_depth: int = 20,
        fidelity_threshold: float = 0.99,
        reward_shaping: bool = True
    ):
        super(QuantumCompilationEnv, self).__init__()
        
        self.target_unitary = target_unitary
        self.num_qubits = num_qubits
        self.gate_set = gate_set
        self.max_depth = max_depth
        self.fidelity_threshold = fidelity_threshold
        self.reward_shaping = reward_shaping
        
        # Action space: Discrete indices into the gate set
        self.action_space = spaces.Discrete(len(gate_set))
        
        # Observation space: Flattened real and imaginary parts of the current unitary
        # Plus current depth
        dim = 2**num_qubits
        obs_dim = 2 * (dim * dim) + 1
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        
        self.reset()

    def _get_obs(self) -> np.ndarray:
        # Get current unitary
        current_unitary = Operator(self.circuit).data
        # Flatten and split into real and imaginary
        obs = np.concatenate([
            current_unitary.real.flatten(),
            current_unitary.imag.flatten(),
            [self.current_depth / self.max_depth]
        ]).astype(np.float32)
        return obs

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
        if options and 'target_unitary' in options:
            self.target_unitary = options['target_unitary']
            
        self.circuit = QuantumCircuit(self.num_qubits)
        self.current_depth = 0
        self.prev_fidelity = self._calculate_fidelity()
        
        return self._get_obs(), {}

    def _calculate_fidelity(self) -> float:
        initial_state = Statevector.from_label('0' * self.num_qubits)
        target_state = initial_state.evolve(Operator(self.target_unitary))
        current_state = Statevector.from_instruction(self.circuit)
        return state_fidelity(target_state, current_state)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        gate_info = self.gate_set[action]
        gate_name = gate_info['name']
        qubits = gate_info['qubits']
        params = gate_info.get('params', [])
        
        # Apply gate
        getattr(self.circuit, gate_name)(*params, *qubits)
        self.current_depth += 1
        
        # Calculate fidelity
        current_fidelity = self._calculate_fidelity()
        
        # Reward function
        reward = 0.0
        terminated = False
        truncated = False
        
        if self.reward_shaping:
            # Reward for improvement in fidelity
            reward += (current_fidelity - self.prev_fidelity) * 10
            # Small penalty for each step to encourage shorter circuits
            reward -= 0.1
        
        if current_fidelity >= self.fidelity_threshold:
            reward += 10.0  # Bonus for reaching target
            terminated = True
        elif self.current_depth >= self.max_depth:
            reward -= 5.0   # Penalty for failing to reach target within max depth
            truncated = True
            
        self.prev_fidelity = current_fidelity
        
        return self._get_obs(), reward, terminated, truncated, {"fidelity": current_fidelity}

    def render(self):
        print(self.circuit.draw())
