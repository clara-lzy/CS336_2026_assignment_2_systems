'''
uv run python cs336_systems/experiment12_distributed_communication_single_node_benckmarkallreduce.py
'''


import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import timeit
from multiprocessing.queues import Queue
import pandas as pd
import matplotlib.pyplot as plt


def run_benchmark_all_reduce_single_node() -> None:

    MB = 1024 ** 2
    list_data_size = [1 * MB, 10 * MB, 100 * MB, 1024 * MB]
    list_world_size = [2, 4, 6]

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    data_type = "float32"

    results = []
    for world_size in list_world_size:
        for data_size in list_data_size:
            
            data_numel = data_size //4

            mp.spawn(
                fn=benchmark_all_reduce_single_node, 
                args=(queue, world_size, "nccl", data_numel, data_type), 
                nprocs=world_size, 
                join=True,
            )

            duration = get_average_duration(queue, world_size)

            results.append({
                "world_size": world_size,
               "data_size": data_size/MB,
               "duration": duration,
            })

    print_results(results)


def benchmark_all_reduce_single_node(
    rank: int, 
    queue: Queue, 
    world_size: int, 
    backend: str, # "gloo" or "nccl"
    data_numel,
    data_type: str, 
) -> None:
    device = setup(rank, world_size, backend)
    dtype = getattr(torch, data_type)

    data = torch.randn(
        (data_numel,),
        device=device,
        dtype=dtype,
    )

    for _ in range(5):
        dist.all_reduce(data, async_op=False)
    torch.cuda.synchronize()
    dist.barrier()

    list_durations = []
    for _ in range(50):
        if device != "cpu":
            torch.cuda.synchronize()
        dist.barrier()
        t_start = timeit.default_timer()

        dist.all_reduce(data, async_op=False)

        if device != "cpu":
            torch.cuda.synchronize()
        dist.barrier()
        t_end = timeit.default_timer()

        list_durations.append(t_end - t_start)

    durations = {rank: list_durations}
    queue.put(durations)

    dist.destroy_process_group()


def setup(
    rank: int,
    world_size: int, 
    backend: str,
) -> str:
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    if backend == "gloo":
        device = "cpu"
        device_id = None
    elif backend == "nccl":
        device = f"cuda:{rank}"
        device_id = torch.device(device)
        torch.cuda.set_device(rank)
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    dist.init_process_group(backend, rank=rank, world_size=world_size,device_id=device_id)

    return device


def get_average_duration(
    queue: Queue, 
    world_size: int,
) -> float:  
    list_results = [list(queue.get().values())[0] for _ in range(world_size)]
    list_durations = [
        sum(list_durations_per_gpu) / len(list_durations_per_gpu) 
        for list_durations_per_gpu in list_results
    ]
    return sum(list_durations) / len(list_durations) 


def print_results(results) -> None:

    df = pd.DataFrame(results)
    pivot_df = df.pivot_table(
        index="data_size",
        columns="world_size",
        values="duration"
    )
    pivot_df.columns.name = "data_size(MB)\\num_GPUs"
    pivot_df.index.name = ""

    print("\nTable: All-Reduce Latency Across Different Data Sizes and GPU Counts (Single Node)")
    print("Average duration (seconds):")
    print(pivot_df.to_string(float_format=lambda x: f"{x:.8f}"))

    # Plot
    plt.figure(figsize=(10, 6))
    for world_size in pivot_df.columns:
        plt.plot(
            pivot_df.index,
            pivot_df[world_size],
            marker="o",
            label=f"{world_size} GPUs"
        )
    plt.xlabel("Data Size (MB)")
    plt.ylabel("Duration (seconds)")
    plt.title("All-Reduce Benchmark (Single Node)")
    plt.xscale("log")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    os.makedirs("data", exist_ok=True)
    plt.savefig(
        "data/all_reduce_benchmark.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print("\nPlot saved at: data/all_reduce_benchmark.png")


if __name__ == "__main__":
    run_benchmark_all_reduce_single_node()


# Table: All-Reduce Latency Across Different Data Sizes and GPU Counts (Single Node)
# Average duration (seconds):
# data_size(MB)\num_GPUs          2          4          6
                                                       
# 1.0                    0.00022360 0.00016643 0.00031780
# 10.0                   0.00023902 0.00035433 0.00036140
# 100.0                  0.00101773 0.00133999 0.00146683
# 1024.0                 0.00795423 0.01082643 0.01190472