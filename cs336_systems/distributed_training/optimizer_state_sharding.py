'''
Run:
uv run cs336_systems/distributed_training/optimizer_state_sharding.py -bop benchmark -oss -mixed_precision

Or run:
NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
uv run nsys profile \
    --pytorch=functions-trace,autograd-shapes-nvtx \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    --cuda-memory-usage=true \
    -o data/ddp_optimizer_state_sharding \
    --force-overwrite=true \
    -- python -u cs336_systems/distributed_training/optimizer_state_sharding.py -bop profile -oss -mixed_precision
'''


import os
import yaml
import torch
import torch.nn as nn
import torch.distributed as dist
from typing import Any
import torch.multiprocessing as mp
import torch.cuda.nvtx as nvtx
from contextlib import nullcontext
from cs336_systems.distributed_training.ddp_naive_or_flattened_gradient import setup, initialize_model, generate_data
from cs336_systems.distributed_training.ddp_overlap_computation_communication import DDPOverlapComputationCommunication, synchronized_timing
from cs336_basics.train_model.cross_entropy import cross_entropy
from cs336_basics.transformer.transformer_lm import TransformerLM
from cs336_basics.train_model.adamw import AdamW


def benchmark_or_profile_optimizer_state_sharding(
    rank: int,
    world_size: int,
    model_class: type[nn.Module],
    config_model: dict[str, Any],
    config_optimizer: dict[str, Any],
    context_length: int,
    batch_size: int,
    mixed_precision: bool = False,
    benchmark_or_profile: str = "benchmark", # "benchmark" or "profile"
    use_optimizer_state_sharding: bool = True,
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

    ddp_model = DDPOverlapComputationCommunication(model)

    ctx_mixed_precision = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if mixed_precision else nullcontext()

    if use_optimizer_state_sharding:
        optimizer = OptimizerStateSharding(
            model.parameters(),
            AdamW,
            **config_optimizer,
        )
    else:
        optimizer = AdamW(
            model.parameters(),
            **config_optimizer,
        )

    for step in range(w+n):
        input_data, output_data = generate_data(
            vocab_size,
            batch_size, 
            context_length,
            device,
        ) 

        if use_optimizer_state_sharding:
            optimizer.optimizer_this_rank.state.clear()
        else:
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
                logits = model(input_data)
                loss = cross_entropy(logits, output_data)

            loss.backward()
            ddp_model.finish_gradient_synchronization()

            optimizer.step()

            t_end_step = synchronized_timing(step,w,benchmark_or_profile)

            if use_nvtx:
                torch.cuda.synchronize()

        if step >= w and benchmark_or_profile == "benchmark":
            t_step.append(t_end_step-t_start_step)

        if step == w + n - 1:
            if benchmark_or_profile == "benchmark":
                gather_results_and_print(
                    rank,world_size,t_step,n,
                    mixed_precision=mixed_precision,
                    use_optimizer_state_sharding=use_optimizer_state_sharding,
                )
            elif rank==0 and benchmark_or_profile == "profile":
                print(f"To inspect GPU profiling, check process PID {os.getpid()}.")

    dist.barrier()
    dist.destroy_process_group()


class OptimizerStateSharding(torch.optim.Optimizer):

    def __init__(self, params, optimizer_cls: type[torch.optim.Optimizer], **kwargs: Any):

        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()

        self.optimizer_cls = optimizer_cls
        self.optimizer_this_rank = None

        self.list_list_record_params_position = []

        super().__init__(params, defaults=kwargs)

    def step(self, closure=None, **kwargs):

        self.optimizer_this_rank.step(closure, **kwargs)

        for i, group in enumerate(self.param_groups):
            for j, param in enumerate(group["params"]):
                param_position_rank = self.list_list_record_params_position[i][j]
                dist.broadcast(param.data, src=param_position_rank)         

    def add_param_group(
        self, 
        param_group: dict[str, Any]
    ): 
        
        super().add_param_group(param_group)

        list_params = []
        list_record_params_position = []
        list_counts = [0] * self.world_size
        for param in param_group["params"]:
            index = list_counts.index(min(list_counts))

            list_record_params_position.append(index)
            if self.rank == index:
                list_params.append(param)

            list_counts[index] += param.numel() * param.element_size()

        param_group_this_rank = param_group.copy()
        param_group_this_rank["params"] = list_params
        self.list_list_record_params_position.append(list_record_params_position)

        if self.optimizer_this_rank is None:
            self.optimizer_this_rank = self.optimizer_cls([param_group_this_rank], **self.defaults)
        else:
            self.optimizer_this_rank.add_param_group(param_group_this_rank)


def gather_results_and_print(
    rank: int,
    world_size: int,
    t_step: list[float],
    n: int,
    mixed_precision: bool = False,
    use_optimizer_state_sharding: bool = True,
) -> None:
    results_step = [None] * world_size

    dist.all_gather_object(
        results_step,
        sum(t_step)/n,
    )

    if rank == 0:
        t_step = sum(results_step) / world_size
        print(f"Using optimizer state sharding: {use_optimizer_state_sharding}")
        print(f"Using mixed precision: {mixed_precision}")
        print(f"Average time per step: {t_step:.6f} seconds")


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

    parser.add_argument(
        "-oss","--use_optimizer_state_sharding",
        action="store_true",
        help="If set, use optimizer state sharding. Otherwise, use standard optimizer.",
    )

    args = parser.parse_args()
    benchmark_or_profile = args.benchmark_or_profile
    mixed_precision = args.mixed_precision
    use_optimizer_state_sharding = args.use_optimizer_state_sharding

    with open("cs336_systems/config/config.yaml", mode="r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    world_size = 2
    model_class = TransformerLM
    config_model = config["model_xl"]
    config_optimizer = config["optimizer"]
    context_length = config["context_length"]
    batch_size = config["batch_size"]

    mp.spawn(
        fn=benchmark_or_profile_optimizer_state_sharding,
        args=(
            world_size,
            model_class,
            config_model,
            config_optimizer,
            context_length,
            batch_size,
            mixed_precision,
            benchmark_or_profile,
            use_optimizer_state_sharding,
        ),
        nprocs=world_size, 
        join=True,
    )