#!/bin/bash

# ./cs336_systems/experiment14_benchmark_profile_ddp_overlap_compu_commu_and_optimizer_state_sharding_and_fsdp.sh

set -e

### FSDP: Fully Sharded Data Parallel:
NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
uv run nsys profile \
    --pytorch=functions-trace,autograd-shapes-nvtx \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    --cuda-memory-usage=true \
    -o data/fsdp \
    --force-overwrite=true \
    -- python -u cs336_systems/distributed_training/timing_profile_fsdp.py -bop profile 

NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
uv run nsys profile \
    --pytorch=functions-trace,autograd-shapes-nvtx \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    --cuda-memory-usage=true \
    -o data/fsdp_mixed_precision \
    --force-overwrite=true \
    -- python -u cs336_systems/distributed_training/timing_profile_fsdp.py -bop profile -mixed_precision

uv run cs336_systems/distributed_training/timing_profile_fsdp.py -bop benchmark
uv run cs336_systems/distributed_training/timing_profile_fsdp.py -bop benchmark -mixed_precision


### DDP with overlapping computation and communication, with and without optimizer state sharding:
uv run cs336_systems/distributed_training/optimizer_state_sharding.py -bop benchmark 
uv run cs336_systems/distributed_training/optimizer_state_sharding.py -bop benchmark -mixed_precision
uv run cs336_systems/distributed_training/optimizer_state_sharding.py -bop benchmark -oss
uv run cs336_systems/distributed_training/optimizer_state_sharding.py -bop benchmark -mixed_precision -oss

NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
uv run nsys profile \
    --pytorch=functions-trace,autograd-shapes-nvtx \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    --cuda-memory-usage=true \
    -o data/ddp_no_sharding \
    --force-overwrite=true \
    -- python -u cs336_systems/distributed_training/optimizer_state_sharding.py -bop profile

NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
uv run nsys profile \
    --pytorch=functions-trace,autograd-shapes-nvtx \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    --cuda-memory-usage=true \
    -o data/ddp_no_sharding_mixed_precision \
    --force-overwrite=true \
    -- python -u cs336_systems/distributed_training/optimizer_state_sharding.py -bop profile -mixed_precision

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
    -- python -u cs336_systems/distributed_training/optimizer_state_sharding.py -bop profile -oss

NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
uv run nsys profile \
    --pytorch=functions-trace,autograd-shapes-nvtx \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    --cuda-memory-usage=true \
    -o data/ddp_optimizer_state_sharding_mixed_precision \
    --force-overwrite=true \
    -- python -u cs336_systems/distributed_training/optimizer_state_sharding.py -bop profile -oss -mixed_precision


### Benchmark results (Average time per step):
# FSDP (mixed precision): 0.613478 seconds
# FSDP (float32): 2.025340 seconds

# No sharding (mixed precision): 0.724619 seconds
# No sharding (float32): 2.002495 seconds

# Optimizer state sharding (mixed precision): 0.693788 seconds
# Optimizer state sharding (float32): 1.972446 seconds


### Profile the peak memory usage:
#                            After_model_initia  Before_backward  Before_opti_step  After_opti_step
# fsdp(float32)                    6.72GiB           33.64GiB         13.02GiB         25.80GiB
# no_sharding(float32)            12.99GiB           39.98GiB         25.85GiB         51.33GiB
# shard_opti_state(float32)       12.99GiB           39.98GiB         25.75GiB         38.35GiB
# fsdp(mixedpreci)                 6.61GiB           25.92GiB          9.81GiB         22.64GiB
# no_sharding(mixedpreci)         12.95GiB           36.32GiB         25.72GiB         51.29GiB
# shard_opti_state(mixedpreci)    12.95GiB           36.32GiB         25.72GiB         38.31GiB

# You can calculate activations, gradients, and optimizer states memory usage: 
#                         Activations(&lowpreci_params_if_mixedpreci)   Gradients   Optimizer_States
# fsdp(float32)                      26.92GiB                            6.31GiB       12.78GiB
# no_sharding(float32)               26.99GiB                           12.86GiB       25.48GiB
# shard_opti_state(float32)          26.99GiB                           12.76GiB       12.60GiB
# fsdp(mixedpreci)                   19.31GiB                            3.20GiB       12.83GiB
# no_sharding(mixedpreci)            23.37GiB                           12.77GiB       25.57GiB
# shard_opti_state(mixedpreci)       23.37GiB                           12.77GiB       12.59GiB