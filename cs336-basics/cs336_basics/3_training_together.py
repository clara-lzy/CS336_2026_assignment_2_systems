'''
Run:

uv run cs336_basics/3_training_together.py -c cs336_basics/config/config_train_tinystories.yaml

uv run cs336_basics/3_training_together.py -c cs336_basics/config/config_train_owt_tinymodel.yaml
'''


from cs336_basics.train_model.train_model import train_model
from cs336_basics.config.load_config import load_config


if __name__ == "__main__":

    # Load configuration
    config = load_config()

    # Train model
    model = train_model(config)