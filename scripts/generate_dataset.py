import numpy as np
import os
import argparse
from qiskit.quantum_info import random_unitary
import pickle
from tqdm import tqdm

def generate_dataset(num_qubits: int, num_samples: int, output_path: str, seed: int = 42):
    """Generate a dataset of random unitaries."""
    np.random.seed(seed)
    dataset = []
    
    print(f"Generating {num_samples} random unitaries for {num_qubits} qubits...")
    for i in tqdm(range(num_samples)):
        u = random_unitary(2**num_qubits, seed=seed + i).data
        dataset.append(u)
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(dataset, f)
    print(f"Dataset saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate random quantum unitary dataset.")
    parser.add_argument("--qubits", type=int, default=2, help="Number of qubits")
    parser.add_argument("--samples", type=int, default=100, help="Number of samples")
    parser.add_argument("--output", type=str, required=True, help="Output file path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    generate_dataset(args.qubits, args.samples, args.output, args.seed)
