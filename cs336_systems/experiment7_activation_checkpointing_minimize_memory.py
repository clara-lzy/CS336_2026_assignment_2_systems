'''
Run:
uv run cs336_systems/experiment7_activation_checkpointing.py
'''


import torch
import torch.nn as nn
import yaml
from contextlib import nullcontext
import pandas as pd
from cs336_basics.transformer.transformer_lm import TransformerLM
from cs336_basics.train_model.cross_entropy import cross_entropy
from cs336_systems.activation_checkpointing.model_minimize_memory import TransformerLM_minimize_memory


# Load configuration
with open("cs336_systems/config/config.yaml", mode="r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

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
    list_num_layers: list[int] | None = None,
    mixed_precision: bool = False,
    num_warmup: int = 3,
):
    if list_num_layers is None:
        list_num_layers = [64, 32, 16, 8, 4, 2, 1]

    if device != "cuda":
        raise ValueError(f"Expected device type 'cuda', but got '{device}'.")

    original_model_peak_memory = []
    checkpointed_model_peak_memory = []
    for num_layers in list_num_layers:
        original_model_peak_memory.append(
            run_model(
                num_layers, 
                TransformerLM, 
                mixed_precision=mixed_precision, 
                num_warmup=num_warmup,
            )
        )
        checkpointed_model_peak_memory.append(
            run_model(
                num_layers, 
                TransformerLM_minimize_memory, 
                mixed_precision=mixed_precision, 
                num_warmup=num_warmup,
            )
        )

    print_results(
        list_num_layers,
        original_model_peak_memory,
        checkpointed_model_peak_memory,
    )


def print_results(
    list_num_layers: list[int],
    original_model_peak_memory: list[float],
    checkpointed_model_peak_memory: list[float],
)-> None:
    dict = {
        "Number of Layers": list_num_layers,
        "Original Model": original_model_peak_memory,
        "Checkpointed Model": checkpointed_model_peak_memory
    }
    df = pd.DataFrame(dict)

    print("\nActivation Checkpointing peak memory usage results")
    print(df)


def run_model(
        num_layers: int,
        model_class: type[nn.Module],
        mixed_precision: bool = False,
        num_warmup: int = 3,
    ) -> float:
        config_model["num_layers"] = num_layers

        model = initialize_model(model_class)

        def func():
            ctx_mixed_precision = (
                torch.autocast(device_type=device, dtype=torch.bfloat16)
                if mixed_precision else nullcontext()
            )
            with ctx_mixed_precision:
                model.zero_grad()
                logits = model(input_data)
                loss = cross_entropy(logits, output_data)
                loss.backward()

        for _ in range(num_warmup):
            func()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        func()
        torch.cuda.synchronize()
        peak_memory = torch.cuda.max_memory_allocated() / 1024**2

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


# results:
# Activation Checkpointing peak memory usage results
#    Number of Layers  Original Model  Checkpointed Model
# 0                64    81501.319824        52706.972168
# 1                32    41134.538574        27089.722168
# 2                16    20950.476074        14154.597168
# 3                 8    10858.444824         7687.034668
# 4                 4     5812.429199         4453.253418
# 5                 2     3289.421387         2836.362793
# 6                 1     2027.917480         2027.917480