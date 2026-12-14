#!/bin/bash

# ./cs336_systems/experiment13_benchmark_profile_ddp_naive_and_flattened_gradient_and_overlap_computation_communication.sh

set -e

uv run cs336_systems/distributed_training/ddp_naive_or_flattened_gradient.py -bop benchmark
uv run cs336_systems/distributed_training/ddp_naive_or_flattened_gradient.py -bop benchmark -fg
uv run cs336_systems/distributed_training/ddp_overlap_computation_communication.py -bop benchmark


NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
uv run nsys profile \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    -o data/ddp_naive_or_flattened_gradient \
    --force-overwrite=true \
    -- python -u cs336_systems/distributed_training/ddp_naive_or_flattened_gradient.py -bop profile -fg


NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
uv run nsys profile \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    -o data/ddp_overlap_computation_communication \
    --force-overwrite=true \
    -- python -u cs336_systems/distributed_training/ddp_overlap_computation_communication.py -bop profile


# DDP Benchmarking(flatten_gradients=False)

# DDP Benchmarking(flatten_gradients=False)
# Average all-reduce time: 0.061038 s
# Average step time:       2.008674 s
# All-reduce / Step ratio:  0.0304

# DDP Benchmarking(flatten_gradients=True)
# Average all-reduce time: 0.059035 s
# Average step time:       2.004481 s
# All-reduce / Step ratio:  0.0295

# DDP overlapping computation and communication benchmarking:
# Average time per step: 1.987031 seconds