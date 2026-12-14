import argparse
import yaml
from typing import Any


def load_config() -> dict[str, Any]:
    # Load configuration file from the command-line argument
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c", "--config", 
        type=str, 
        required=True,
        help="Path to the YAML config file",
    )
    args = parser.parse_args()

    with open(args.config, mode="r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config