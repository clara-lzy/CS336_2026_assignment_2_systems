'''
Run:
uv run cs336_basics/experiment4_my_batch.py -c cs336_basics/config/config_train_tinystories.yaml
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
    config["checkpoints_dir"]= "data/xxxcheckpoints_TinyStoriesV2-GPT4-train"
    config["wandb_project_name"] = "cs336_a1_batch_size"

    # batch32
    np.random.seed(42)  # For train_data_loading function
    torch.manual_seed(42)  # For model parameters initialization
    config["val_performance_step_interval"] = 400
    config["learning_rate_schedule"]["Tw"] = 80
    config["learning_rate_schedule"]["Tc"] = 5000
    config["batch_size"] = 32
    config["learning_rate_schedule"]["lr_max"]= 0.00075
    config["learning_rate_schedule"]["lr_min"]= 0.000075
    config["wandb_run_name"] = f"batch_size_{config["batch_size"]}"
    model = train_model(config)

    # batch64
    np.random.seed(42)  # For train_data_loading function
    torch.manual_seed(42)  # For model parameters initialization
    config["val_performance_step_interval"] = 200
    config["learning_rate_schedule"]["Tw"] = 40
    config["learning_rate_schedule"]["Tc"] = 2500
    config["batch_size"] = 64
    config["learning_rate_schedule"]["lr_max"]= 0.0015
    config["learning_rate_schedule"]["lr_min"]= 0.00015
    config["wandb_run_name"] = f"batch_size_{config["batch_size"]}"
    model = train_model(config)


    # batch128
    np.random.seed(42)  # For train_data_loading function
    torch.manual_seed(42)  # For model parameters initialization
    config["val_performance_step_interval"] = 100
    config["learning_rate_schedule"]["Tw"] = 20
    config["learning_rate_schedule"]["Tc"] = 1250
    config["batch_size"] = 128
    config["learning_rate_schedule"]["lr_max"]= 0.003
    config["learning_rate_schedule"]["lr_min"]= 0.0003
    config["wandb_run_name"] = f"batch_size_{config["batch_size"]}"
    model = train_model(config)
