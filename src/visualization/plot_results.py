import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os

def plot_performance_comparison(csv_path: str, output_dir: str):
    df = pd.read_csv(csv_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Fidelity vs Depth Scatter Plot
    plt.figure(figsize=(10, 6))
    plt.scatter(df['rl_depth'], df['rl_fidelity'], label='RL Agent', alpha=0.6)
    plt.scatter(df['qiskit_depth'], df['qiskit_fidelity'], label='Qiskit Transpiler', alpha=0.6, marker='x')
    plt.axhline(y=0.99, color='r', linestyle='--', label='Threshold (0.99)')
    plt.xlabel('Circuit Depth')
    plt.ylabel('State Fidelity')
    plt.title('Fidelity vs Depth: RL Agent vs Qiskit Transpiler')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'fidelity_vs_depth.png'))
    plt.close()
    
    # 2. Depth Distribution Histogram
    plt.figure(figsize=(10, 6))
    sns.histplot(df['rl_depth'], label='RL Agent', kde=True, color='blue', alpha=0.5)
    sns.histplot(df['qiskit_depth'], label='Qiskit Transpiler', kde=True, color='orange', alpha=0.5)
    plt.xlabel('Circuit Depth')
    plt.ylabel('Frequency')
    plt.title('Distribution of Circuit Depths')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'depth_distribution.png'))
    plt.close()

    # 3. Boxplot for Fidelity
    plt.figure(figsize=(8, 6))
    melted_df = df.melt(value_vars=['rl_fidelity', 'qiskit_fidelity'], var_name='Method', value_name='Fidelity')
    sns.boxplot(x='Method', y='Fidelity', data=melted_df)
    plt.title('Fidelity Comparison')
    plt.savefig(os.path.join(output_dir, 'fidelity_boxplot.png'))
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="Path to evaluation CSV")
    parser.add_argument("--output", type=str, default="quantum_rl_optimizer/results/plots", help="Output directory")
    args = parser.parse_args()
    plot_performance_comparison(args.csv, args.output)
