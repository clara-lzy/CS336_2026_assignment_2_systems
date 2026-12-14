'''
uv run python cs336_systems/experiment10_benchmark_compiled_model.py
'''


import pandas as pd
from profile_benchmark.benchmark import run_benchmark


def main() -> None:
    t_forward_vanilla,_ =run_benchmark(
        model_type = "xl",
        context_length = 512,
        timing_what = "forward",
        use_compiler = False,
    )
    t_forward_compiled,_ =run_benchmark(
        model_type = "xl",
        context_length = 512,
        timing_what = "forward",
        use_compiler = True,
    )
    t_full_vanilla,_ =run_benchmark(
        model_type = "xl",
        context_length = 512,
        timing_what = "full",
        use_compiler = False,
    )
    t_full_compiled,_ =run_benchmark(
        model_type = "xl",
        context_length = 512,
        timing_what = "full",
        use_compiler = True,
    )

    results_dict = {
        "use_compiler": [False, True],
        "forward_timing": [t_forward_vanilla, t_forward_compiled],
        "full_timing": [t_full_vanilla, t_full_compiled],
    }

    results = pd.DataFrame(results_dict)
    print("Benchmark Results:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()


# Benchmark Results:
#   use_compiler  forward_timing  full_timing
#          False        0.418038     1.427860
#           True        0.367060     1.268317