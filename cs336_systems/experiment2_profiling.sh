
#!/bin/bash

# ./cs336_systems/experiment2_profiling.sh

set -e

run_profile() {
    model_type=$1
    context_length=$2
    time_type=$3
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
            -m "$model_type" \
            -c "$context_length" \
            -t "$time_type" 
}

run_profile medium 1024 full data/medium_1024_full_A800_80GB
run_profile medium 512  full data/medium_512_full_A800_80GB
run_profile xl 512 full data/xl_512_full_A800_80GB
run_profile xl 256 full data/xl_256_full_A800_80GB
run_profile xl 128 full data/xl_128_full_A800_80GB

run_profile xl 512 forward_backward data/xl_512_forward_backward_A800_80GB
run_profile xl 512 forward data/xl_512_forward_A800_80GB


# Results
# A800 80GB
# Model	Context Length Matrix Multiplication Time (%)
# XL	    128	       65.3%(timing_what=full)
# Medium	512	       72.1%(timing_what=full)
# Medium	1024	   70.6%(timing_what=full)
# XL	    256	       76.5%(timing_what=full)
# XL	    512	       82.3%(timing_what=full)
# XL	    512        91.0%(timing_what=forward)