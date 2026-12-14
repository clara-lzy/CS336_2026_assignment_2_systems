'''
Run:
uv run cs336_systems/distributed_training/ddp_naive_or_flattened_gradient.py

Or run:
NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
uv run nsys profile \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    -o data/ddp_naive_or_flattened_gradient \
    --force-overwrite=true \
    -- python -u cs336_systems/distributed_training/ddp_naive_or_flattened_gradient.py -bop profile -fg
'''


import math
from typing import Any
import os
import yaml
import timeit
import torch
import torch.nn as nn 
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.cuda.nvtx as nvtx
from contextlib import nullcontext
from cs336_basics.train_model.cross_entropy import cross_entropy
from cs336_basics.train_model.adamw import AdamW 
from cs336_basics.transformer.transformer_lm import TransformerLM


def benchmark_or_profile_ddp_naive_or_flattened_gradient(
    rank: int,
    world_size: int,
    model_class: type[nn.Module],
    config_model: dict[str, Any],
    config_optimizer: dict[str, Any],
    context_length: int,
    batch_size: int,
    flatten_gradients: bool,
    benchmark_or_profile: str = "benchmark", # "benchmark" or "profile"
    w: int = 5, # Number of warmup steps
    n: int = 20, # Number of benchmarking steps
) -> None:
    
    setup(rank, world_size)

    device = torch.device("cuda")
    vocab_size = config_model["vocab_size"]

    model = initialize_model(
        model_class, 
        config_model, 
        context_length,
        device,
    )

    for param in model.parameters():
        dist.broadcast(param.data, src=0)

    optimizer = initialize_optimizer(
        config_optimizer,
        model,
    )

    if benchmark_or_profile == "profile":
        n = 1
        os.makedirs("data", exist_ok=True)
    elif benchmark_or_profile == "benchmark":
        t_all_reduce = []
        t_step = []
    else:
        raise ValueError(f"Invalid value for benchmark_or_profile: {benchmark_or_profile}. Must be 'benchmark' or 'profile'.")
    
    for step in range(w+n):
        input_data, output_data = generate_data(
            vocab_size,
            batch_size, 
            context_length,
            device,
        ) 
        
        t_start_step = synchronized_timing(step,w,n,"step",benchmark_or_profile)

        ctx_nvtx = nvtx.range("func") if rank==0 and benchmark_or_profile == "profile" and step >= w else nullcontext()
        with ctx_nvtx:
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_data)
            loss = cross_entropy(logits, output_data)
            loss.backward()

            t_start_all_reduce = synchronized_timing(step,w,n,"all_reduce",benchmark_or_profile)

            if flatten_gradients:
                num_all_reduce = 2
                list_params = [param for param in model.parameters()]
                list_gradients = [param.grad for param in model.parameters()]
                len_gradients = len(list_gradients)
                len_per_all_reduce = math.ceil(len_gradients / num_all_reduce)
                for i in range(num_all_reduce):
                    start = i * len_per_all_reduce
                    end = min(start + len_per_all_reduce, len_gradients)
                    flattened_gradients = torch._utils._flatten_dense_tensors(list_gradients[start:end])
                    dist.all_reduce(flattened_gradients, async_op=False)
                    unflattened_gradients = torch._utils._unflatten_dense_tensors(flattened_gradients, list_gradients[start:end])
                    for param, grad in zip(list_params[start:end], unflattened_gradients):
                        param.grad = grad / world_size
            else:
                for param in model.parameters():
                    dist.all_reduce(param.grad, async_op=False)
                    param.grad.div_(world_size)

            t_end_all_reduce = synchronized_timing(step,w,n,"all_reduce",benchmark_or_profile)

            optimizer.step()

        t_end_step = synchronized_timing(step,w,n,"step",benchmark_or_profile)

        if step >= w and benchmark_or_profile == "benchmark":
            t_all_reduce.append(t_end_all_reduce-t_start_all_reduce)
            t_step.append(t_end_step-t_start_step)

        if step == w + n - 1:
            if benchmark_or_profile == "benchmark": 
                gather_results_and_print(
                    rank,world_size,t_all_reduce,t_step,n,flatten_gradients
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


def gather_results_and_print(
    rank: int,
    world_size: int,
    t_all_reduce: list[float],
    t_step: list[float],
    n: int,
    flatten_gradients: bool,
) -> None:
    results_all_reduce = [None] * world_size
    results_step = [None] * world_size

    dist.all_gather_object(
        results_all_reduce,
        sum(t_all_reduce)/(n-n//2),
    )
    dist.all_gather_object(
        results_step,
        sum(t_step)/(n//2),
    )

    if rank == 0:
        t_all_reduce = sum(results_all_reduce) / world_size
        t_step = sum(results_step) / world_size
        ratio = t_all_reduce / t_step

        print(f"DDP Benchmarking(flatten_gradients={flatten_gradients})")
        print(f"Average all-reduce time: {t_all_reduce:.6f} s")
        print(f"Average step time:       {t_step:.6f} s")
        print(f"All-reduce / Step ratio:  {ratio:.4f}")


def synchronized_timing(
    step: int,
    w: int,
    n: int,
    timing_what: str,
    benchmark_or_profile: str,
 ) -> float:
    if step >= w and benchmark_or_profile=="benchmark" and (
        (timing_what == "step" and step < w + n // 2) or (timing_what == "all_reduce" and step >= w + n // 2)
    ):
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


def initialize_optimizer(
    config_optimizer: dict[str, Any],
    model: torch.nn.Module,
) -> torch.optim.Optimizer:
    return AdamW(
        model.parameters(),
        config_optimizer["lr"], 
        config_optimizer["betas"], 
        config_optimizer["eps"], 
        config_optimizer["weight_decay"],
    )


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
        "-fg", "--flatten_gradients",
        action="store_true",
        help="If set, gradients will be flattened before all-reduce.",
    )
    args = parser.parse_args()
    benchmark_or_profile = args.benchmark_or_profile
    flatten_gradients = args.flatten_gradients

    with open("cs336_systems/config/config.yaml", mode="r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    world_size = 2
    model_class = TransformerLM
    config_model = config["model_xl"]
    config_optimizer = config["optimizer"]
    context_length = config["context_length"]
    batch_size = config["batch_size"]

    mp.spawn(
        fn=benchmark_or_profile_ddp_naive_or_flattened_gradient,
        args=(
            world_size,
            model_class,
            config_model,
            config_optimizer,
            context_length,
            batch_size,
            flatten_gradients,
            benchmark_or_profile,
        ),
        nprocs=world_size, 
        join=True,
    )