import os
import sys
import yaml
import argparse
import subprocess
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)


def run_ablation(base_config_path: str):

    config_path = base_config_path

    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    reward_strategies = [True, False]
    results = []

    reports_dir = os.path.join(PROJECT_ROOT, "results", "reports")
    plots_dir = os.path.join(PROJECT_ROOT, "results", "plots")

    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    for strategy in reward_strategies:

        strategy_name = (
            "with_shaping"
            if strategy
            else "no_shaping"
        )

        print(f"\nRunning ablation: {strategy_name}")

        temp_config = config.copy()

        temp_config["reward_shaping"] = strategy
        temp_config["run_name"] = f"ablation_{strategy_name}"

        # Reduce runtime
        temp_config["total_timesteps"] = 20000

        temp_config_path = os.path.join(
            PROJECT_ROOT,
            f"temp_config_{strategy_name}.yaml"
        )

        with open(temp_config_path, "w") as f:
            yaml.dump(temp_config, f)

        # --------------------------------------------------
        # TRAIN
        # --------------------------------------------------

        train_cmd = [
            sys.executable,
            os.path.join(PROJECT_ROOT, "scripts", "train.py"),
            "--config",
            temp_config_path
        ]

        train_result = subprocess.run(train_cmd)

        if train_result.returncode != 0:
            print(
                f"Training failed for {strategy_name}"
            )
            continue

        # --------------------------------------------------
        # MODEL PATH
        # --------------------------------------------------

        model_dir = config["model_dir"]

        if not os.path.isabs(model_dir):
            model_dir = os.path.join(
                PROJECT_ROOT,
                model_dir
            )

        model_path = os.path.join(
            model_dir,
            f"ablation_{strategy_name}_final.zip"
        )

        # --------------------------------------------------
        # EVALUATION
        # --------------------------------------------------

        eval_output = os.path.join(
            reports_dir,
            f"ablation_{strategy_name}.csv"
        )

        dataset_path = config["dataset_path"]

        if not os.path.isabs(dataset_path):
            dataset_path = os.path.join(
                PROJECT_ROOT,
                dataset_path
            )

        eval_cmd = [
            sys.executable,
            os.path.join(PROJECT_ROOT, "scripts", "evaluate.py"),
            "--model_path",
            model_path,
            "--dataset",
            dataset_path,
            "--algo",
            config["algorithm"],
            "--qubits",
            str(config["num_qubits"]),
            "--num_samples",
            "10",
            "--output",
            eval_output
        ]

        eval_result = subprocess.run(eval_cmd)

        if eval_result.returncode != 0:
            print(
                f"Evaluation failed for {strategy_name}"
            )
            continue

        if not os.path.exists(eval_output):
            print(
                f"Missing evaluation file: {eval_output}"
            )
            continue

        df = pd.read_csv(eval_output)

        results.append(
            {
                "strategy": strategy_name,
                "mean_fidelity": df["rl_fidelity"].mean(),
                "mean_depth": df["rl_depth"].mean(),
            }
        )

        if os.path.exists(temp_config_path):
            os.remove(temp_config_path)

    if len(results) == 0:
        print("No successful ablation runs.")
        return

    # --------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------

    summary_df = pd.DataFrame(results)

    summary_csv = os.path.join(
        reports_dir,
        "ablation_summary.csv"
    )

    summary_df.to_csv(summary_csv, index=False)

    # --------------------------------------------------
    # PLOT
    # --------------------------------------------------

    fig, ax1 = plt.subplots(figsize=(10, 6))

    x = range(len(summary_df))

    ax1.bar(
        x,
        summary_df["mean_fidelity"],
        width=0.4
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(summary_df["strategy"])
    ax1.set_ylabel("Mean Fidelity")
    ax1.set_title(
        "Ablation Study: Reward Shaping"
    )

    plot_path = os.path.join(
        plots_dir,
        "ablation_study.png"
    )

    plt.tight_layout()
    plt.savefig(plot_path)

    print("\nAblation Study Complete")
    print(f"Summary CSV: {summary_csv}")
    print(f"Plot: {plot_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="configs/ppo_config.yaml"
    )

    args = parser.parse_args()

    run_ablation(args.config)