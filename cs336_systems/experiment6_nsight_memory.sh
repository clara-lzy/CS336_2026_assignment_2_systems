#!/bin/bash

# ./cs336_systems/experiment6_nsight_memory.sh

set -e

NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
uv run nsys profile \
    --force-overwrite=true \
    --trace=cuda,cudnn,cublas,osrt,nvtx \
    --pytorch=functions-trace,autograd-shapes-nvtx \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    --cuda-memory-usage=true \
    -o data/me_xl_512_forward_backward \
    python cs336_systems/profile_benchmark/myprofile.py -m xl -c 512 -t forward_backward 

uv run python cs336_systems/profile_benchmark/myprofile.py -m xl -c 512 -t forward_backward -memory_profile -memory_profile_file_name xl_512_forward_backward_memory_profile

NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
uv run nsys profile \
    --force-overwrite=true \
    --trace=cuda,cudnn,cublas,osrt,nvtx \
    --pytorch=functions-trace,autograd-shapes-nvtx \
    --capture-range=nvtx \
    --capture-range-end=stop \
    --nvtx-capture=func \
    --cuda-memory-usage=true \
    -o data/me_xl_512_forward_backward_mixed_precision \
    python cs336_systems/profile_benchmark/myprofile.py -m xl -c 512 -t forward_backward -mixed_precision 

uv run python cs336_systems/profile_benchmark/myprofile.py -m xl -c 512 -t forward_backward -mixed_precision -memory_profile -memory_profile_file_name xl_512_forward_backward_mixed_precision_memory_profile