'''
Run:
uv run cs336_systems/experiment4_timing_mixed_precision.py
'''


import torch
import pandas as pd
from cs336_systems.profile_benchmark.benchmark import run_benchmark


def main(w: int = 5, n: int = 10):

    model_types = [
        "small", 
        "medium", 
        "large",
        "xl", 
        "10b",
    ]
    mixed_precisions = [False, True]
    mean_times = []

    for model_type in model_types:
        for mixed_precision in mixed_precisions:
            try:
                mean_time, _ = run_benchmark(
                    model_type = model_type, 
                    timing_what = "forward_backward", 
                    w = w, 
                    n = n,
                    mixed_precision=mixed_precision,
                )
                mean_times.append(mean_time)
            except torch.cuda.OutOfMemoryError:
                mean_times.append(float("nan"))

    mean_dict = {"Mixed Precision": mixed_precisions}
    for i, model_type in enumerate(model_types):
        mean_dict[model_type] = mean_times[i*len(mixed_precisions):(i+1)*len(mixed_precisions)]

    df_mean = pd.DataFrame(mean_dict)

    print("\nBenchmarking results (w={}, n={}, timing_what='forward_backward'):\n".format(w, n))
    print("Mean Times (seconds):")
    print(df_mean.to_string(index=False))


if __name__ == "__main__":
    main()


# Results:
## H20 96GB
# Benchmarking results (w=5, n=10, timing_what='forward_backward'):
# Mean Times (seconds):
#  Mixed Precision    small   medium    large       xl  10b
#            False 0.092154 0.277725 0.593765 1.808749  NaN
#             True 0.048466 0.117933 0.230055 0.543168  NaN


 