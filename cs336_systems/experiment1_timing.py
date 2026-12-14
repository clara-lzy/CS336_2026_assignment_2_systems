'''
Run:
uv run cs336_systems/experiment1_timing.py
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
    timing_whats = ["forward", "forward_backward", "full"]
    mean_times = []
    std_times = []

    for model_type in model_types:
        for timing_what in timing_whats:
            try:
                mean_time, std_time = run_benchmark(
                    model_type = model_type, 
                    timing_what = timing_what, 
                    w = w, 
                    n = n,
                )
                mean_times.append(mean_time)
                std_times.append(std_time)
            except torch.cuda.OutOfMemoryError:
                mean_times.append(float("nan"))
                std_times.append(float("nan"))

    mean_dict = {"Timing Mode": timing_whats}
    std_dict = {"Timing Mode": timing_whats}
    for i, model_type in enumerate(model_types):
        mean_dict[model_type] = mean_times[i*len(timing_whats):(i+1)*len(timing_whats)]
        std_dict[model_type] = std_times[i*len(timing_whats):(i+1)*len(timing_whats)]

    df_mean = pd.DataFrame(mean_dict)
    df_std = pd.DataFrame(std_dict)

    print("\nBenchmarking results (w={}, n={}):\n".format(w, n))
    print("Mean Times (seconds):")
    print(df_mean.to_string(index=False))
    print("\nStandard Deviations (seconds):")
    print(df_std.to_string(index=False))


if __name__ == "__main__":
    main(w=5, n=10)
    main(w=0, n=10)
    main(w=1, n=10)
    main(w=2, n=10)

# Results:
## RTX PRO 6000(96GB) 

# Benchmarking results (w=5, n=10):

# Mean Times (seconds):
#      Timing Mode    small   medium    large       xl      10b
#          forward 0.018354 0.049759 0.115625 0.332001 1.057074
# forward_backward 0.054791 0.152263 0.343551 0.919392      NaN
#             full 0.065254 0.172984 0.388813 1.197037      NaN

# Standard Deviations (seconds):
#      Timing Mode    small   medium    large       xl      10b
#          forward 0.000326 0.000145 0.000039 0.000066 0.000911
# forward_backward 0.000119 0.000128 0.000577 0.000260      NaN
#             full 0.006697 0.000219 0.000185 0.000460      NaN

# Benchmarking results (w=0, n=10):

# Mean Times (seconds):
#      Timing Mode    small   medium    large       xl      10b
#          forward 0.017993 0.049690 0.115687 0.331913 1.059763
# forward_backward 0.054584 0.152555 0.342956 0.921730      NaN
#             full 0.062568 0.173108 0.389197 1.199981      NaN

# Standard Deviations (seconds):
#      Timing Mode    small   medium    large       xl     10b
#          forward 0.000156 0.000107 0.000072 0.000060 0.00131
# forward_backward 0.000142 0.000369 0.000469 0.000776     NaN
#             full 0.001374 0.000329 0.000377 0.004602     NaN

# Benchmarking results (w=1, n=10):

# Mean Times (seconds):
#      Timing Mode    small   medium    large       xl      10b
#          forward 0.017901 0.049636 0.115851 0.332007 1.061376
# forward_backward 0.054661 0.152268 0.343183 0.922291      NaN
#             full 0.065441 0.173012 0.388952 1.198919      NaN

# Standard Deviations (seconds):
#      Timing Mode    small   medium    large       xl      10b
#          forward 0.000044 0.000062 0.000484 0.000095 0.000519
# forward_backward 0.000041 0.000281 0.000377 0.000351      NaN
#             full 0.007514 0.000170 0.000236 0.000501      NaN

# Benchmarking results (w=2, n=10):

# Mean Times (seconds):
#      Timing Mode    small   medium    large       xl      10b
#          forward 0.017889 0.049628 0.115663 0.331974 1.062048
# forward_backward 0.054815 0.152320 0.343799 0.922698      NaN
#             full 0.061872 0.173046 0.389057 1.199389      NaN

# Standard Deviations (seconds):
#      Timing Mode    small   medium    large       xl      10b
#          forward 0.000050 0.000025 0.000036 0.000073 0.000462
# forward_backward 0.000043 0.000223 0.000888 0.000438      NaN
#             full 0.000052 0.000152 0.000320 0.000560      NaN

 