#!/bin/bash

# ./cs336_systems/experiment5_memory_profiling.sh

set -e

run_profile() {
    context_length=$1
    time_type=$2
    precision=$3
    output=$4

    NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
    uv run nsys profile \
        --trace=cuda,nvtx,osrt,cudnn,cublas \
        --pytorch=functions-trace,autograd-shapes-nvtx \
        --capture-range=nvtx \
        --capture-range-end=stop \
        --nvtx-capture=func \
        -o "$output" \
        -- python -u cs336_systems/profile_benchmark/myprofile.py \
            -m xl \
            -c "$context_length" \
            -t "$time_type" \
            $precision \
            -memory_profile \
            -memory_profile_file_name "$(basename "$output")"
}


run_profile 512 full -mixed_precision data/xl_512_full_A100_80GB_mixed_precision
run_profile 512 forward_backward -mixed_precision data/xl_512_forward_backward_A100_80GB_mixed_precision
run_profile 512 forward -mixed_precision data/xl_512_forward_A100_80GB_mixed_precision

run_profile 512 full "" data/xl_512_full_A100_80GB
run_profile 512 forward_backward "" data/xl_512_forward_backward_A100_80GB
run_profile 512 forward "" data/xl_512_forward_A100_80GB

run_profile 256 full -mixed_precision data/xl_256_full_A100_80GB_mixed_precision
run_profile 256 forward_backward -mixed_precision data/xl_256_forward_backward_A100_80GB_mixed_precision
run_profile 256 forward -mixed_precision data/xl_256_forward_A100_80GB_mixed_precision

run_profile 256 full "" data/xl_256_full_A100_80GB
run_profile 256 forward_backward "" data/xl_256_forward_backward_A100_80GB
run_profile 256 forward "" data/xl_256_forward_A100_80GB

