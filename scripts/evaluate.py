import sys
import os

# --------------------------------------------------
# Add project root to Python path
# --------------------------------------------------
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import pickle
import numpy as np
import pandas as pd

from tqdm import tqdm

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import (
    Operator,
    state_fidelity,
    Statevector
)

from stable_baselines3 import PPO, DQN

from src.env.quantum_env import QuantumCompilationEnv
from src.env.gate_sets import get_universal_gate_set

def evaluate_rl_agent(model, env, num_episodes=10):
    fidelities = []
    depths = []
    
    for _ in range(num_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        while not (done or truncated):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
        
        fidelities.append(info['fidelity'])
        depths.append(env.unwrapped.current_depth)
        
    return np.mean(fidelities), np.mean(depths)

def evaluate_qiskit_transpiler(target_unitary, num_qubits):
    qc = QuantumCircuit(num_qubits)
    qc.unitary(Operator(target_unitary), range(num_qubits))
    
    # Transpile with high optimization level
    transpiled_qc = transpile(qc, basis_gates=['rx', 'ry', 'rz', 'cx', 'h', 't', 'tdg'], optimization_level=3)
    
    # Calculate fidelity (should be near 1.0 for exact transpilation)
    initial_state = Statevector.from_label('0' * num_qubits)
    target_state = initial_state.evolve(Operator(target_unitary))
    current_state = Statevector.from_instruction(transpiled_qc)
    fidelity = state_fidelity(target_state, current_state)
    
    return fidelity, transpiled_qc.depth()

def main(args):
    # Load dataset
    dataset_path = args.dataset

    if not os.path.isabs(dataset_path):
        dataset_path = os.path.join(PROJECT_ROOT, dataset_path)

    dataset_path = os.path.normpath(dataset_path)

    with open(dataset_path, "rb") as f:
        dataset = pickle.load(f)
    
    num_qubits = args.qubits
    gate_set = get_universal_gate_set(num_qubits)
    
    # Load model
    if args.algo.upper() == 'PPO':
        model = PPO.load(args.model_path)
    else:
        model = DQN.load(args.model_path)
    
    results = []
    
    print(f"Evaluating on {args.num_samples} samples...")
    for i in tqdm(range(min(args.num_samples, len(dataset)))):
        target_unitary = dataset[i]
        
        # RL Evaluation
        env = QuantumCompilationEnv(target_unitary, num_qubits, gate_set, max_depth=args.max_depth)
        rl_fidelity, rl_depth = evaluate_rl_agent(model, env, num_episodes=1)
        
        # Qiskit Evaluation
        q_fidelity, q_depth = evaluate_qiskit_transpiler(target_unitary, num_qubits)
        
        results.append({
            'sample': i,
            'rl_fidelity': rl_fidelity,
            'rl_depth': rl_depth,
            'qiskit_fidelity': q_fidelity,
            'qiskit_depth': q_depth
        })
        
    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    output_path = args.output

    if not os.path.isabs(output_path):
        output_path = os.path.join(PROJECT_ROOT, output_path)

    output_path = os.path.normpath(output_path)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df.to_csv(output_path, index=False)

    print(f"Results saved to {output_path}")
    print(f"Results saved to {args.output}")
    print("\nSummary Statistics:")
    print(df[['rl_fidelity', 'rl_depth', 'qiskit_fidelity', 'qiskit_depth']].mean())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--algo", type=str, default="PPO")
    parser.add_argument("--qubits", type=int, default=2)
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--max_depth", type=int, default=20)
    parser.add_argument(
    "--output",
    type=str,
    default="results/reports/eval_results.csv"
    )
    args = parser.parse_args()
    main(args)
