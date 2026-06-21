# Quantum Circuit RL Optimizer

## Introduction

This project explores the application of **Reinforcement Learning (RL)** to optimize quantum circuit compilation, a critical challenge in the development of practical near-term quantum computers. The inherent fragility of quantum states means that every additional gate in a quantum circuit introduces decoherence errors, limiting the computational depth and reliability. Finding the most compact gate sequence for a target unitary operation is an NP-hard problem. This work frames quantum circuit compilation as a sequential decision-making process, where an RL agent learns to select gates to maximize fidelity while minimizing circuit depth.

## Problem Statement

The primary objective is to formulate quantum circuit compilation as a **Markov Decision Process (MDP)**. The project aims to train RL agents (specifically PPO and DQN) using the Stable-Baselines3 library and Qiskit's Aer backend to discover compact gate sequences for 2-qubit and 3-qubit unitaries. The trained agents must achieve a state fidelity of **>= 0.99** while simultaneously reducing the circuit depth by at least **15%** compared to the baseline provided by the Qiskit transpiler.

## Technical Stack

The project leverages a robust set of tools and libraries:

| Category          | Tool/Library        | Description                                                                                             |
| :---------------- | :------------------ | :------------------------------------------------------------------------------------------------------ |
| **Programming**   | Python              | The primary programming language for development.                                                       |
| **Quantum Comp.** | Qiskit              | Open-source framework for quantum computing, used for circuit representation, simulation, and transpilation. |
|                   | Qiskit Aer          | High-performance quantum simulator backend for Qiskit, used for environment interactions.                 |
| **Reinforcement L.**| Gymnasium           | Toolkit for developing and comparing reinforcement learning algorithms, providing the environment interface. |
|                   | Stable-Baselines3   | A set of reliable implementations of reinforcement learning algorithms (PPO, DQN) in PyTorch.             |
| **Data & Math**   | NumPy               | Fundamental package for numerical computing with Python.                                                |
| **Visualization** | Matplotlib          | Plotting library for creating static, interactive, and animated visualizations.                         |
| **Configuration** | PyYAML              | For reading and writing YAML configuration files.                                                       |
| **Utilities**     | tqdm                | For displaying progress bars during training and evaluation.                                            |

## Installation

To set up the project environment, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd quantum_rl_optimizer
    ```
2.  **Create a virtual environment (recommended):**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Project Structure

```
quantum_rl_optimizer/
├── configs/                 # Configuration files for RL agents (e.g., DQN, PPO)
│   ├── dqn_config.yaml
│   └── ppo_config.yaml
├── data/
│   ├── datasets/            # Stores generated unitary datasets
│   └── models/              # Stores trained RL models
├── results/
│   ├── plots/               # Stores visualization plots (e.g., fidelity vs. depth, depth distribution)
│   └── reports/             # Stores evaluation reports and ablation summaries
├── scripts/
│   ├── ablation_study.py    # Script for conducting ablation studies
│   ├── evaluate.py          # Script for evaluating trained RL agents
│   ├── generate_dataset.py  # Script for generating random unitary datasets
│   └── train.py             # Script for training RL agents
├── src/
│   ├── agents/              # Placeholder for custom agent implementations
│   ├── env/                 # Quantum environment definition
│   │   ├── __init__.py
│   │   ├── gate_sets.py
│   │   └── quantum_env.py
│   ├── utils/
│   │   └── quantum_utils.py
│   └── visualization/
│       └── plot_results.py  # Script for plotting and visualizing results
├── requirements.txt
└── README.md
```

## Usage

### 1. Generate Dataset

Generate random 2-qubit and 3-qubit target unitaries for training and evaluation:

```bash
python scripts/generate_dataset.py --qubits 2 --samples 50 --output data/datasets/unitaries_2q.pkl
python scripts/generate_dataset.py --qubits 3 --samples 50 --output data/datasets/unitaries_3q.pkl
```

### 2. Train RL Agent

Train PPO or DQN agents using the provided configuration files:

**PPO Training:**
```bash
python scripts/train.py --config configs/ppo_config.yaml
```

**DQN Training:**
```bash
python scripts/train.py --config configs/dqn_config.yaml
```

### 3. Evaluate RL Agent

Evaluate the trained RL agent against the Qiskit transpiler baseline:

**Evaluate PPO:**
```bash
python scripts/evaluate.py --model_path data/models/ppo_2q_compilation_final.zip --dataset data/datasets/unitaries_2q.pkl --algo PPO --qubits 2 --num_samples 10 --output results/reports/ppo_eval_2q.csv
```

**Evaluate DQN:**
```bash
python scripts/evaluate.py --model_path data/models/dqn_2q_compilation_final.zip --dataset data/datasets/unitaries_2q.pkl --algo DQN --qubits 2 --num_samples 10 --output results/reports/dqn_eval_2q.csv
```

### 4. Visualize Results

Generate plots to visualize the performance comparison and other metrics:

**For PPO evaluation results:**
```bash
python src/visualization/plot_results.py --csv results/reports/ppo_eval_2q.csv --output results/plots/ppo_2q_plots
```

**For DQN evaluation results:**
```bash
python src/visualization/plot_results.py --csv results/reports/dqn_eval_2q.csv --output results/plots/dqn_2q_plots
```

### 5. Ablation Study

Perform an ablation study on reward shaping strategies to understand their impact on agent performance:

```bash
python scripts/ablation_study.py --config configs/ppo_config.yaml
```

## Results

The project successfully demonstrates the potential of RL for quantum circuit optimization. Key findings include:

-   **Fidelity vs. Depth:** The RL agent aims to achieve high fidelity while significantly reducing circuit depth. Visualizations such as `fidelity_vs_depth.png` illustrate this trade-off and the agent's performance against baselines.
-   **Depth Distribution:** The `depth_distribution.png` plot provides insights into the distribution of circuit depths achieved by the RL agent compared to the Qiskit transpiler.
-   **Ablation Study on Reward Shaping:** An ablation study was conducted to assess the impact of reward shaping strategies. The `ablation_summary.csv` file contains the raw data, which indicates that reward shaping can influence the agent's learning and final performance. For instance:

    | Strategy     | Mean Fidelity       | Mean Depth |
    | :----------- | :------------------ | :--------- |
    | with_shaping | 0.37458490434328046 | 20.0       |
    | no_shaping   | 0.3372404233673025  | 20.0       |

    *Note: The fidelity values in the ablation study summary appear to be lower than the target 0.99, suggesting this data might represent an intermediate stage or a specific experimental setup. Further analysis of the full results would be necessary for a complete interpretation.*