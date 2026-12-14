'''
Run:
NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
uv run nsys profile \
    --trace=cuda,nvtx,osrt,cudnn,cublas \
    --pytorch=functions-trace,autograd-shapes-nvtx \
    --cudabacktrace=all \
    --python-backtrace=cuda \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    -o data/medium_512_forward \
    -- python -u cs336_systems/profile_benchmark/myprofile.py -m medium -c 512 -t forward

NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
uv run nsys profile \
    --trace=cuda,nvtx,osrt,cudnn,cublas \
    --pytorch=functions-trace,autograd-shapes-nvtx \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    -o data/xl_1024_full_A800_80GB \
    -- python -u cs336_systems/profile_benchmark/myprofile.py -m xl -c 1024 -t full -mixed_precision -memory_profile -memory_profile_file_name xl_1024_full_A800_80GB
'''


import torch
import torch.nn as nn
import torch.cuda.nvtx as nvtx
from contextlib import nullcontext
import yaml
from typing import Callable
import os
from cs336_basics.train_model.train_model import initialize_optimizer
from cs336_basics.transformer.transformer_lm import TransformerLM
from cs336_basics.train_model.cross_entropy import cross_entropy


def run_myprofile(
    model_type: str, # Type of the model to use (e.g., 'small', 'medium', 'large', 'xl', '10b')
    context_length: int | None = None,
    timing_what: str = "full",
    model_class: type[nn.Module] | None = None,
    w: int = 5,
    mixed_precision: bool = False,
    memory_profile: bool = False,
    memory_profile_file_name: str | None = None,
    use_compiler: bool = False,
) -> None:

    with open("cs336_systems/config/config.yaml", mode="r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if context_length is None:
        context_length = config["context_length"]

    os.makedirs("data", exist_ok=True)

    myprofile(
        config[f"model_{model_type}"],
        context_length,
        config["batch_size"],
        optimizer_config=config["optimizer"],
        timing_what=timing_what,
        model_class=model_class,
        w=w,
        mixed_precision=mixed_precision,
        memory_profile=memory_profile,
        memory_profile_file_name=memory_profile_file_name,
        use_compiler=use_compiler,
    )


def myprofile(
    model_config: dict,
    context_length: int,
    batch_size: int,
    optimizer_config: dict | None = None,
    timing_what: str = "full",  # Timing mode: "forward" (forward pass only), "forward_backward" (forward + backward), or "full" (forward + backward + optimizer step)
    model_class: type[nn.Module] | None = None,
    w: int = 5,
    mixed_precision: bool = False,
    memory_profile: bool = False,
    memory_profile_file_name: str | None = None,
    use_compiler: bool = False,
) -> None:
    if memory_profile and memory_profile_file_name is None:
        memory_profile_file_name = f"memory_snapshot"

    if model_class is None:
        model_class = TransformerLM

    model = model_class(  
        model_config["num_layers"],
        model_config["vocab_size"], 
        model_config["d_model"],
        model_config["num_heads"],
        context_length,
        model_config["theta_rope"],
        model_config["d_ff"],
        model_config["use_mask"],
        model_config["device"], 
        dtype = None if model_config["dtype"] is None else getattr(torch, model_config["dtype"]),
    )

    if use_compiler:
        model = torch.compile(model)

    if timing_what == "full":
        if optimizer_config is None:
            raise ValueError("optimizer_config must be provided when timing_what is 'full'.")
        optimizer = initialize_optimizer(optimizer_config, model)

    device = next(model.parameters()).device
    device_type = device.type
    if device_type != "cuda":
        raise ValueError(f"Expected device type 'cuda', but got '{device_type}'.")

    data = torch.randint(
        0,
        model_config["vocab_size"],
        (batch_size, context_length + 1),
        device=device,
    )
    input_data = data[:, :-1]
    output_data = data[:, 1:]

    if timing_what == "forward":
        def func():
            with torch.no_grad():
                logits = model(input_data)

    elif timing_what == "forward_backward":
        def func():
            model.zero_grad()
            logits = model(input_data)
            loss = cross_entropy(logits, output_data)
            loss.backward()

    elif timing_what == "full":
        def func():
            optimizer.zero_grad()
            logits = model(input_data)
            loss = cross_entropy(logits, output_data)
            loss.backward()
            optimizer.step()

    else:
        raise ValueError(
            f"Invalid timing_what: '{timing_what}'. "
            "Expected 'forward', 'forward_backward', or 'full'."
        )
    
    def func_wrapper(
        nvtx_range: bool = True,
    ):
        ctx_nvtx = nvtx.range("func") if nvtx_range else nullcontext()
        ctx_mixed_precision = torch.autocast(device_type=device_type, dtype=torch.bfloat16) if mixed_precision else nullcontext()
        with ctx_nvtx:
            with ctx_mixed_precision:
                return func()

    general_profile(
        func_wrapper,
        w=w,
        memory_profile=memory_profile,
        memory_profile_file_name=memory_profile_file_name,
    )


def general_profile(
    func_wrapper: Callable[[bool], None],
    w: int = 5,
    memory_profile: bool = False,
    memory_profile_file_name: str | None = None,
) -> None:
    for _ in range(w):
        func_wrapper(False)  # Warm-up runs without NVTX range
    torch.cuda.synchronize() 

    if memory_profile:
        # Start recording memory history.
        torch.cuda.memory._record_memory_history(max_entries=1000000)

        func_wrapper(True)

        # Save a pickle file to be loaded by PyTorch's online tool.
        torch.cuda.memory._dump_snapshot(f"data/{memory_profile_file_name}.pickle")
        # Stop recording history.
        torch.cuda.memory._record_memory_history(enabled=None)
    else:
        func_wrapper(True) 


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m", "--model_type", 
        type=str, 
        required=True,
    )
    parser.add_argument(
        "-c", "--context_length",
        type=int,
        default=None,
    )
    parser.add_argument(
        "-t", "--timing_what",
        type=str,
        choices=["forward", "forward_backward", "full"],
        required=True,
    )
    parser.add_argument(
        "-mixed_precision",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "-memory_profile",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "-memory_profile_file_name",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    run_myprofile(
        model_type=args.model_type,
        context_length=args.context_length,
        timing_what=args.timing_what,
        mixed_precision=args.mixed_precision,
        memory_profile=args.memory_profile,
        memory_profile_file_name=args.memory_profile_file_name,
    )