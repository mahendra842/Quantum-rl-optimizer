# Quantum Circuit RL Optimizer - Evaluation Report

## Date: {DATE}

## Model Evaluated: {MODEL_NAME}

## Configuration

```yaml
{CONFIG_CONTENT}
```

## Evaluation Summary

| Metric             | RL Agent (Mean) | Qiskit Transpiler (Mean) |
|--------------------|-----------------|--------------------------|
| Fidelity           | {RL_FIDELITY}   | {QISKIT_FIDELITY}        |
| Circuit Depth      | {RL_DEPTH}      | {QISKIT_DEPTH}           |

## Detailed Results

See `eval_results.csv` for detailed per-sample results.

## Visualizations

- **Fidelity vs Depth Scatter Plot:**
  ![Fidelity vs Depth](plots/fidelity_vs_depth.png)

- **Distribution of Circuit Depths:**
  ![Depth Distribution](plots/depth_distribution.png)

- **Fidelity Comparison Boxplot:**
  ![Fidelity Boxplot](plots/fidelity_boxplot.png)

## Ablation Study (if applicable)

### Reward Shaping Effect

| Strategy       | Mean Fidelity | Mean Depth |
|----------------|---------------|------------|
| With Shaping   | {SHAPING_FID} | {SHAPING_DEPTH} |
| Without Shaping| {NOSHAPING_FID} | {NOSHAPING_DEPTH} |

![Ablation Study Plot](plots/ablation_study.png)
