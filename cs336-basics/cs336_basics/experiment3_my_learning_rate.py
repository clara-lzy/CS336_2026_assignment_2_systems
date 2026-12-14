'''
Run:
uv run cs336_basics/experiment3_my_learning_rate.py -c cs336_basics/config/config_train_tinystories.yaml
'''


import numpy as np
import torch
from cs336_basics.config.load_config import load_config
from cs336_basics.train_model.train_model import train_model


if __name__ == "__main__":

    # Load configuration
    config = load_config()

    # learning rate list
    lrs_max_list = [
        0.001,
        0.001,
        0.001,
        0.002,
        0.003,
    ]
    lrs_min_list = [
        0.00005,
        0.0001,
        0.00001,
        0.0001,
        0.0001,
    ]

    # Train model
    config["wandb_project_name"] = "cs336_a1_learning_rate_new"
    for lr_max, lr_min in zip(lrs_max_list, lrs_min_list):
        # Set random seeds for reproducibility
        np.random.seed(42)  # For train_data_loading function
        torch.manual_seed(42)  # For model parameters initialization、
        
        config["learning_rate_schedule"]["lr_max"] = lr_max
        config["learning_rate_schedule"]["lr_min"] = lr_min

        config["checkpoints_dir"] = f"data/xxxcheckpoints_TinyStoriesV2-GPT4-train/lrs_{lr_max}_{lr_min}"
        config["wandb_run_name"] = f"lrs_{lr_max}_{lr_min}"
        model = train_model(config)