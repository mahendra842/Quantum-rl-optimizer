import sys
import os

# ------------------------------------------------------------------
# Add project root to Python path
# ------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import yaml
import pickle
import logging

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from src.env.quantum_env import QuantumCompilationEnv
from src.env.gate_sets import get_universal_gate_set


def train(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    logger = logging.getLogger(__name__)

    # --------------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------------
    dataset_path = os.path.join(PROJECT_ROOT, config["dataset_path"])
    with open(dataset_path, "rb") as f:
        dataset = pickle.load(f)

    target_unitary = dataset[0]

    num_qubits = config["num_qubits"]

    gate_set = get_universal_gate_set(num_qubits)

    # --------------------------------------------------------------
    # Environment
    # --------------------------------------------------------------
    env = QuantumCompilationEnv(
        target_unitary=target_unitary,
        num_qubits=num_qubits,
        gate_set=gate_set,
        max_depth=config["max_depth"],
        fidelity_threshold=config["fidelity_threshold"],
        reward_shaping=config.get("reward_shaping", True)
    )

    env = Monitor(env)

    # --------------------------------------------------------------
    # RL Algorithm
    # --------------------------------------------------------------
    algorithm = config["algorithm"].upper()

    if algorithm == "PPO":
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=config["learning_rate"],
            n_steps=config["n_steps"],
            batch_size=config["batch_size"],
            seed=config["seed"]
        )

    elif algorithm == "DQN":
        model = DQN(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=config["learning_rate"],
            buffer_size=config["buffer_size"],
            batch_size=config["batch_size"],
            seed=config["seed"]
        )

    else:
        raise ValueError(
            f"Unsupported algorithm: {algorithm}"
        )

    # --------------------------------------------------------------
    # Create model directory
    # --------------------------------------------------------------
    model_dir = os.path.join(PROJECT_ROOT, config["model_dir"])
    os.makedirs(model_dir, exist_ok=True)

    save_dir = os.path.join(
        config["model_dir"],
        config["run_name"]
    )

    os.makedirs(save_dir, exist_ok=True)

    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=save_dir,
        name_prefix="model"
    )

    # --------------------------------------------------------------
    # Train
    # --------------------------------------------------------------
    logger.info(
        f"Starting training for "
        f"{config['total_timesteps']} timesteps"
    )

    model.learn(
        total_timesteps=config["total_timesteps"],
        callback=checkpoint_callback,
        progress_bar=True
    )

    # --------------------------------------------------------------
    # Save final model
    # --------------------------------------------------------------
    final_model_path = os.path.join(
        config["model_dir"],
        f"{config['run_name']}_final"
    )

    model.save(final_model_path)

    logger.info(
        f"Training complete. Model saved at:\n"
        f"{final_model_path}.zip"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train RL agent for quantum compilation"
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file"
    )

    args = parser.parse_args()

    train(args.config)