'''
Run:
uv run cs336_basics/experiment3_my_learning_rate_small_data.py -c cs336_basics/config/config_train_tinystories.yaml
'''


import numpy as np
import torch
from cs336_basics.train_model.train_model import train_model
from cs336_basics.config.load_config import load_config


if __name__ == "__main__":

    # Load configuration
    config = load_config()

    config["total_tokens_processed"] = 40960000 # 40000000
    config["checkpoint_step_interval"] = None
    config["val_performance_step_interval"] = 200
    config["learning_rate_schedule"]["Tw"] = 40
    config["learning_rate_schedule"]["Tc"] = 2500
    config["checkpoints_dir"]= "data/xxxcheckpoints_TinyStoriesV2-GPT4-train"
    # learning rate list
    lrs_max_list = [
        200,
        20,
        2,
        0.2,
        0.02,
        0.002,
        0.0002,
        0.00002,
    ]
    lrs_min_list = [
        10,
        1,
        0.1,
        0.01,
        0.001,
        0.0001,
        0.00001,
        0.000001,
    ]

    # Train model
    config["wandb_project_name"] = "cs336_a1_learning_rate_small_data"
    for lr_max, lr_min in zip(lrs_max_list, lrs_min_list):

        np.random.seed(42)  # For train_data_loading function
        torch.manual_seed(42)  # For model parameters initialization、
        
        config["learning_rate_schedule"]["lr_max"] = lr_max
        config["learning_rate_schedule"]["lr_min"] = lr_min

        config["checkpoints_dir"] = f"data/checkpoints_TinyStoriesV2-GPT4-train/lrs_{lr_max}_{lr_min}"
        config["wandb_run_name"] = f"lrs_{lr_max}_{lr_min}"
        model = train_model(config)