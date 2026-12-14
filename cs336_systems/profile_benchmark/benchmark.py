'''
Run:
uv run cs336_systems/profile_benchmark/benchmark.py
'''


import torch
import torch.nn as nn
import timeit
from contextlib import nullcontext
import yaml
from cs336_basics.transformer.transformer_lm import TransformerLM
from cs336_basics.train_model.train_model import initialize_optimizer
from cs336_basics.train_model.cross_entropy import cross_entropy


def run_benchmark(
    model_type: str, # Type of the model to use (e.g., 'small', 'medium', 'large', 'xl', '10b')
    context_length: int | None = None,
    timing_what: str = "full",
    model_class: type[nn.Module] | None = None,
    w: int = 5,
    n: int = 10,
    print_results: bool = False,
    mixed_precision: bool = False,
    use_compiler: bool = False,
) -> tuple[float, float]:

    with open("cs336_systems/config/config.yaml", mode="r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if context_length is None:
        context_length = config["context_length"]

    return benchmark(
        config[f"model_{model_type}"],
        context_length,
        config["batch_size"],
        optimizer_config=config["optimizer"],
        timing_what=timing_what,
        model_class=model_class,
        w=w,
        n=n,
        print_results=print_results,
        mixed_precision=mixed_precision,
        use_compiler=use_compiler,
    )


def benchmark(
    model_config: dict,
    context_length: int,
    batch_size: int,
    optimizer_config: dict | None = None,
    timing_what: str = "full",  # Timing mode: "forward" (forward pass only), "forward_backward" (forward + backward), or "full" (forward + backward + optimizer step)
    model_class: type[nn.Module] | None = None,
    w: int = 5,
    n: int = 10,
    print_results: bool = False,
    mixed_precision: bool = False,
    use_compiler: bool = False,
) -> tuple[float, float]:

    if model_class is None:
        model_class = TransformerLM

    model = model_class(  
        model_config["num_layers"],
        model_config["vocab_size"], 
        model_config["d_model"],
        model_config["num_heads"],
        context_length,
        model_config["theta_rope"],
        model_config["d_ff"],
        model_config["use_mask"],
        model_config["device"], 
        dtype = None if model_config["dtype"] is None else getattr(torch, model_config["dtype"]),
    )

    if use_compiler:
        model = torch.compile(model)

    if timing_what == "full":
        if optimizer_config is None:
            raise ValueError("optimizer_config must be provided when timing_what is 'full'.")
        optimizer = initialize_optimizer(optimizer_config, model)

    device = next(model.parameters()).device
    device_type = device.type
    if device_type != "cuda":
        raise ValueError(f"Expected device type 'cuda', but got '{device_type}'.")

    data = torch.randint(
        0,
        model_config["vocab_size"],
        (batch_size, context_length + 1),
        device=device,
    )
    input_data = data[:, :-1]
    output_data = data[:, 1:]

    if timing_what == "forward":
        def func():
            with torch.no_grad():
                logits = model(input_data)

    elif timing_what == "forward_backward":
        def func():
            model.zero_grad()
            logits = model(input_data)
            loss = cross_entropy(logits, output_data)
            loss.backward()

    elif timing_what == "full":
        def func():
            optimizer.zero_grad()
            logits = model(input_data)
            loss = cross_entropy(logits, output_data)
            loss.backward()
            optimizer.step()

    else:
        raise ValueError(
            f"Invalid timing_what: '{timing_what}'. "
            "Expected 'forward', 'forward_backward', or 'full'."
        )
    
    def func_wrapper():
        ctx = torch.autocast(device_type=device_type, dtype=torch.bfloat16) if mixed_precision else nullcontext()
        with ctx:
            return func()

    mean_time, std_time = general_benchmark(func_wrapper, w=w, n=n)

    if print_results:
        print(f"Timing mode: {timing_what}")
        print(f"Mean time: {mean_time:.6f} seconds")
        print(f"Standard deviation: {std_time:.6f} seconds")

    return mean_time, std_time


def general_benchmark(
    func_wrapper,
    w: int = 5,
    n: int = 10,
    print_results: bool = False,
) -> tuple[float, float]:
    for _ in range(w):
        func_wrapper()
    torch.cuda.synchronize() 

    t = []
    for _ in range(n):
        torch.cuda.synchronize()
        start = timeit.default_timer()

        func_wrapper()

        torch.cuda.synchronize()
        end = timeit.default_timer()

        t.append(end-start)

    mean_time = sum(t) / len(t)
    std_time = (sum((x - mean_time) ** 2 for x in t) / len(t)) ** 0.5

    if print_results:
        print(f"Mean time: {mean_time:.6f} seconds")
        print(f"Standard deviation: {std_time:.6f} seconds")
    return mean_time, std_time 


if __name__ == "__main__":

    mean_time, std_time = run_benchmark(
        model_type="medium",
        context_length=512,
        timing_what="forward",
        w=5,
        n=10,
        print_results=True,
        mixed_precision=True,
    )