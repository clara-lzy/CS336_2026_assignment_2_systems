'''
Run:
uv run cs336_systems/experiment8_activation_checkpointing_one_step_recomputation.py
'''


import torch
import torch.nn as nn
import yaml
from contextlib import nullcontext
import pandas as pd
from cs336_basics.train_model.cross_entropy import cross_entropy
from cs336_systems.activation_checkpointing.model_one_step_recomputation import TransformerLM_one_step_recomputation


# Load configuration
with open("cs336_systems/config/config.yaml", mode="r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

config["context_length"] = 2048
config["batch_size"] = 4

config_model = config["model_xl"]
context_length = config["context_length"]
batch_size = config["batch_size"]
vocab_size = config_model["vocab_size"]
device = config_model["device"]

# Generate random input and output data for testing
data = torch.randint(
    0,
    vocab_size,
    (batch_size, context_length + 1),
    device=device,
)
input_data = data[:, :-1]
output_data = data[:, 1:]


def main(
    list_checkpoint_block_size: list[int] | None = None,
    mixed_precision: bool = False,
    num_warmup: int = 3,
):
    if list_checkpoint_block_size is None:
        list_checkpoint_block_size = [32,16,12,8,6,4,2,1]

    if device != "cuda":
        raise ValueError(f"Expected device type 'cuda', but got '{device}'.")

    peak_memory = []
    for checkpoint_block_size in list_checkpoint_block_size:
        peak_memory.append(
            run_model(
                checkpoint_block_size, 
                mixed_precision=mixed_precision, 
                num_warmup=num_warmup,
            )
        )

    print_results(
        list_checkpoint_block_size,
        peak_memory,
    )


def print_results(
    list_checkpoint_block_size: list[int],
    peak_memory: list[float],
)-> None:
    results_dict = {
        "Checkpoint Block Size": list_checkpoint_block_size,
        "Peak Memory (MB)": peak_memory,
    }
    df = pd.DataFrame(results_dict)

    print("\nActivation Checkpointing peak memory usage results")
    print(df.to_string(index=False))


def run_model(
        checkpoint_block_size: int,
        mixed_precision: bool = False,
        num_warmup: int = 3,
    ) -> float:
    try:
        model = initialize_model(TransformerLM_one_step_recomputation)

        def func():
            ctx_mixed_precision = (
                torch.autocast(device_type=device, dtype=torch.bfloat16)
                if mixed_precision else nullcontext()
            )
            with ctx_mixed_precision:
                model.zero_grad()
                logits = model(input_data, checkpoint_block_size)
                loss = cross_entropy(logits, output_data)
                loss.backward()

        for _ in range(num_warmup):
            func()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        func()
        torch.cuda.synchronize()
        peak_memory = torch.cuda.max_memory_allocated() / 1024**2

    except torch.cuda.OutOfMemoryError:
        peak_memory = float("nan")

    return peak_memory


def initialize_model(
    model_class: type[nn.Module] | None = None,
) -> torch.nn.Module:
    return model_class(  
        config_model["num_layers"],
        config_model["vocab_size"], 
        config_model["d_model"],
        config_model["num_heads"],
        context_length,
        config_model["theta_rope"],
        config_model["d_ff"],
        config_model["use_mask"],
        config_model["device"], 
        dtype = None if config_model["dtype"] is None else getattr(torch, config_model["dtype"]),
    )


if __name__ == "__main__":
    main()


# Results
# Activation Checkpointing peak memory usage results
#   Checkpoint Block Size  Peak Memory (MB)
#                 32               NaN
#                 16               NaN
#                 12               NaN
#                  8      81979.249512
#                  6      69778.476074
#                  4      57578.077637
#                  2      45375.304199
#                  1      39275.011230