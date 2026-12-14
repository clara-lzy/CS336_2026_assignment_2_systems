'''
Run:
uv run cs336_systems/distributed_training/timing_profile_fsdp.py -bop benchmark -mixed_precision

Or run:
NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
uv run nsys profile \
    --pytorch=functions-trace,autograd-shapes-nvtx s\
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    --cuda-memory-usage=true \
    -o data/fsdp \
    --force-overwrite=true \
    -- python -u cs336_systems/distributed_training/timing_profile_fsdp.py -bop profile -mixed_precision
'''


import torch
import torch.nn as nn
import torch.distributed as dist
import os
import yaml
from typing import Any
import torch.multiprocessing as mp
import torch.cuda.nvtx as nvtx
from contextlib import nullcontext
import timeit
from cs336_systems.distributed_training.fsdp import FSDP
from cs336_basics.train_model.cross_entropy import cross_entropy
from cs336_basics.transformer.transformer_lm import TransformerLM
from cs336_basics.train_model.adamw import AdamW


def benchmark_or_profile_fsdp(
    rank: int,
    world_size: int,
    model_class: type[nn.Module],
    config_model: dict[str, Any],
    config_optimizer: dict[str, Any],
    context_length: int,
    batch_size: int,
    mixed_precision: bool = False,
    benchmark_or_profile: str = "benchmark", # "benchmark" or "profile"
    w: int = 5, # Number of warmup steps
    n: int = 10, # Number of benchmarking steps
) -> None:
    setup(rank, world_size)

    device = torch.device("cuda")
    vocab_size = config_model["vocab_size"]

    if benchmark_or_profile == "profile":
        n = 1
        os.makedirs("data", exist_ok=True)
    elif benchmark_or_profile == "benchmark":
        t_step = []
    else:
        raise ValueError(f"Invalid value for benchmark_or_profile: {benchmark_or_profile}. Must be 'benchmark' or 'profile'.")

    model = initialize_model(
        model_class, 
        config_model, 
        context_length,
        device,
    )

    fsdp_model = FSDP(model,compute_dtype=torch.bfloat16 if mixed_precision else None)
    
    ctx_mixed_precision = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if mixed_precision else nullcontext()

    optimizer = AdamW(
        fsdp_model.parameters(),
        **config_optimizer,
    )

    for step in range(w+n):
        input_data, output_data = generate_data(
            vocab_size,
            batch_size, 
            context_length,
            device,
        ) 

        optimizer.state.clear()

        use_profiler = (
            benchmark_or_profile == "profile"
            and step == w
        )
        use_nvtx = rank == 0 and use_profiler

        ctx_nvtx = nvtx.range("func") if use_nvtx else nullcontext()

        if use_profiler:
            torch.cuda.synchronize()
            dist.barrier()

        with ctx_nvtx:
            t_start_step = synchronized_timing(step,w,benchmark_or_profile)

            optimizer.zero_grad(set_to_none=True)

            with ctx_mixed_precision:
                logits = fsdp_model(input_data)
                loss = cross_entropy(logits, output_data)

            loss.backward()
            fsdp_model.finish_gradient_synchronization(save_lowerprecision_gradients=True)

            optimizer.step()

            t_end_step = synchronized_timing(step,w,benchmark_or_profile)

            if use_nvtx:
                torch.cuda.synchronize()

        if step >= w and benchmark_or_profile == "benchmark":
            t_step.append(t_end_step-t_start_step)

        if step == w + n - 1:
            if benchmark_or_profile == "benchmark":
                gather_results_and_print(
                    rank,world_size,t_step,n,mixed_precision
                )
            elif rank==0 and benchmark_or_profile == "profile":
                print(f"To inspect GPU profiling, check process PID {os.getpid()}.")

    dist.barrier()
    dist.destroy_process_group()


def setup(
    rank: int,
    world_size: int, 
) -> None:
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    torch.cuda.set_device(rank)
    device_id = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world_size,device_id=device_id)


def synchronized_timing(
    step: int,
    w: int,
    benchmark_or_profile: str,
 ) -> float:
    if step >= w and benchmark_or_profile == "benchmark":
        torch.cuda.synchronize()
        dist.barrier()
        return timeit.default_timer()
    else:
        return 0


def generate_data(
    vocab_size: int,
    batch_size: int, 
    context_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.randint(
        0,
        vocab_size,
        (batch_size, context_length + 1),
        device=device,
    )
    input_data = data[:, :-1]
    output_data = data[:, 1:]
    return input_data, output_data


def initialize_model(
    model_class: type[nn.Module], 
    config_model: dict[str, Any], 
    context_length: int,
    device: torch.device,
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
        device, 
        dtype = None if config_model["dtype"] is None else getattr(torch, config_model["dtype"]),
    )


def gather_results_and_print(
    rank: int,
    world_size: int,
    t_step: list[float],
    n: int,
    mixed_precision: bool,
) -> None:
    results_step = [None] * world_size

    dist.all_gather_object(
        results_step,
        sum(t_step)/n,
    )

    if rank == 0:
        t_step = sum(results_step) / world_size
        print(f"FSDP (mixed precision: {mixed_precision}): Average time per step: {t_step:.6f} seconds")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-bop", "--benchmark_or_profile",
        type=str, 
        default="benchmark",
        help="Choose between 'benchmark' or 'profile'.",
    )
    parser.add_argument(
        "-mixed_precision",
        action="store_true",
        default=False,
    )

    args = parser.parse_args()
    benchmark_or_profile = args.benchmark_or_profile
    mixed_precision = args.mixed_precision

    with open("cs336_systems/config/config.yaml", mode="r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    world_size = 2
    model_class = TransformerLM
    config_model = config["model_xl"]
    config_optimizer = config["optimizer"]
    context_length = config["context_length"]
    batch_size = config["batch_size"]

    mp.spawn(
        fn=benchmark_or_profile_fsdp,
        args=(
            world_size,
            model_class,
            config_model,
            config_optimizer,
            context_length,
            batch_size,
            mixed_precision,
            benchmark_or_profile,
        ),
        nprocs=world_size, 
        join=True,
    )