'''
Run:
uv run cs336_systems/distributed_training/ddp_overlap_computation_communication.py

Or run:
NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
uv run nsys profile \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    -o data/ddp_overlap_computation_communication \
    --force-overwrite=true \
    -- python -u cs336_systems/distributed_training/ddp_overlap_computation_communication.py -bop profile
'''


import os
import yaml
import torch
import torch.nn as nn
import torch.distributed as dist
from typing import Any
import torch.multiprocessing as mp
import timeit
import torch.cuda.nvtx as nvtx
from contextlib import nullcontext
from cs336_systems.distributed_training.ddp_naive_or_flattened_gradient import setup, initialize_model, initialize_optimizer, generate_data
from cs336_basics.train_model.cross_entropy import cross_entropy
from cs336_basics.transformer.transformer_lm import TransformerLM


def benchmark_or_profile_ddp_overlapping_computation_communication(
    rank: int,
    world_size: int,
    model_class: type[nn.Module],
    config_model: dict[str, Any],
    config_optimizer: dict[str, Any],
    context_length: int,
    batch_size: int,
    benchmark_or_profile: str = "benchmark", # "benchmark" or "profile"
    w: int = 5, # Number of warmup steps
    n: int = 10, # Number of benchmarking steps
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

    ddp_model = DDPOverlapComputationCommunication(model)

    optimizer = initialize_optimizer(
        config_optimizer,
        ddp_model,
    )

    if benchmark_or_profile == "profile":
        n = 1
        os.makedirs("data", exist_ok=True)
    elif benchmark_or_profile == "benchmark":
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

        t_start_step = synchronized_timing(step,w,benchmark_or_profile)

        ctx_nvtx = nvtx.range("func") if rank==0 and benchmark_or_profile == "profile" and step >= w else nullcontext()
        with ctx_nvtx:
            optimizer.zero_grad(set_to_none=True)
            logits = ddp_model(input_data)
            loss = cross_entropy(logits, output_data)
            loss.backward()
            ddp_model.finish_gradient_synchronization()
            optimizer.step()

        t_end_step = synchronized_timing(step,w,benchmark_or_profile)

        if step >= w and benchmark_or_profile == "benchmark":
            t_step.append(t_end_step-t_start_step)

        if step == w + n - 1:
            if benchmark_or_profile == "benchmark":
                gather_results_and_print(
                    rank,world_size,t_step,n,
                )
            elif rank==0 and benchmark_or_profile == "profile":
                print(f"To inspect GPU profiling, check process PID {os.getpid()}.")
                
    dist.barrier()
    dist.destroy_process_group()


class DDPOverlapComputationCommunication(nn.Module):

    def __init__(
        self,
        module: nn.Module,
    ): 
        super().__init__()

        self.module = module
        self.world_size = dist.get_world_size()

        self.works = []
        self.params_order = []
        def hook(param):
            work = dist.all_reduce(param.grad, async_op=True)
            self.works.append(work)
            self.params_order.append(param)

        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(hook)
            
    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self): 

        for work, param in zip(self.works, self.params_order):
            work.wait()
            param.grad.div_(self.world_size)

        self.works.clear()
        self.params_order.clear()


def gather_results_and_print(
    rank: int,
    world_size: int,
    t_step: list[float],
    n: int,
) -> None:
    results_step = [None] * world_size

    dist.all_gather_object(
        results_step,
        sum(t_step)/n,
    )

    if rank == 0:
        t_step = sum(results_step) / world_size
        print(f"DDP overlapping computation and communication benchmarking:")
        print(f"Average time per step: {t_step:.6f} seconds")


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
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-bop", "--benchmark_or_profile",
        type=str, 
        default="benchmark",
        help="Choose between 'benchmark' or 'profile'.",
    )

    args = parser.parse_args()
    benchmark_or_profile = args.benchmark_or_profile

    with open("cs336_systems/config/config.yaml", mode="r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    world_size = 2
    model_class = TransformerLM
    config_model = config["model_xl"]
    config_optimizer = config["optimizer"]
    context_length = config["context_length"]
    batch_size = config["batch_size"]

    mp.spawn(
        fn=benchmark_or_profile_ddp_overlapping_computation_communication,
        args=(
            world_size,
            model_class,
            config_model,
            config_optimizer,
            context_length,
            batch_size,
            benchmark_or_profile,
        ),
        nprocs=world_size, 
        join=True,
    )