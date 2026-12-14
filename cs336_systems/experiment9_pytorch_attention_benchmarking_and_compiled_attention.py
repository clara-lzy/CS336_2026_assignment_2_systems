'''
uv run python cs336_systems/experiment9_pytorch_attention_benchmarking_and_compiled_attention.py
'''


import torch
import timeit
import pandas as pd
from contextlib import nullcontext
from jaxtyping import Float
from typing import Callable
from cs336_basics.transformer.scaled_dot_product_attention import scaled_dot_product_attention


def main_benchmark_multihead_self_attention(
    w: int = 5,
    n: int = 100,
    mixed_precision: bool = False,
    use_compiled_attention: bool = False,
) -> None:
    
    list_context_lengths = [256, 1024, 4096, 8192, 16384]
    list_d_model = [16, 32, 64, 128]

    results = []
    for context_length in list_context_lengths:
        for d_model in list_d_model:
            t_forward, t_backward, peak_memory_forward = benchmark_multihead_self_attention(
                d_model=d_model,
                context_length=context_length,
                w=w,
                n=n,
                mixed_precision=mixed_precision,
                use_compiled_attention=use_compiled_attention
            )
            results.append({
                "context_length": context_length,
                "d_model": d_model,
                "forward (s)": t_forward,
                "backward (s)": t_backward,
                "peak_memory (MB)": peak_memory_forward,
            })

    df = pd.DataFrame(results)
    print(f"Benchmarking Scaled Dot Product Attention with mixed_precision={mixed_precision}, use_compiled_attention={use_compiled_attention}")
    print(df.to_string(index=False))


def benchmark_multihead_self_attention(
    d_model: int,
    context_length: int,
    w: int = 5,
    n: int = 100,
    mixed_precision: bool = False,
    use_compiled_attention: bool = False,
) -> tuple[float, float, float]:
    
    q, k, v, grad_output = generate_data(d_model, context_length)

    if use_compiled_attention:
        func_scaled_dot_product_attention = torch.compile(scaled_dot_product_attention)
    else:
        func_scaled_dot_product_attention = scaled_dot_product_attention

    try:
        try:
            t_forward, t_backward = benchmark_forward_backward(q, k, v, grad_output, w=w, n=n, mixed_precision=mixed_precision, func_scaled_dot_product_attention=func_scaled_dot_product_attention)
        except torch.cuda.OutOfMemoryError:
            t_forward = benchmark_forward(q, k, v, w=w, n=n, mixed_precision=mixed_precision, func_scaled_dot_product_attention=func_scaled_dot_product_attention)
            t_backward = float('nan')
        peak_memory_forward = func_peak_memory_forward(q, k, v, mixed_precision=mixed_precision, func_scaled_dot_product_attention=func_scaled_dot_product_attention)

    except torch.cuda.OutOfMemoryError:
        t_forward, t_backward, peak_memory_forward = float('nan'), float('nan'), float('nan')

    return t_forward, t_backward, peak_memory_forward


def func_peak_memory_forward(
    q: Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    k: Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    v: Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    mixed_precision: bool = False,
    func_scaled_dot_product_attention: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = scaled_dot_product_attention,
) -> float:
    ctx = create_autocast_context(mixed_precision)
    reset_gradients(q, k, v)
    with ctx:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        output = func_scaled_dot_product_attention(q, k, v)

        torch.cuda.synchronize()
        peak_memory_forward = torch.cuda.max_memory_allocated() / 1024**2
    return peak_memory_forward


def benchmark_forward_backward(
    q: Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    k: Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    v: Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    grad_output: Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    w: int = 5,
    n: int = 100,
    mixed_precision: bool = False,
    func_scaled_dot_product_attention: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = scaled_dot_product_attention,
) -> tuple[float, float]:
    for _ in range(w):
        ctx = create_autocast_context(mixed_precision)
        with ctx:
            reset_gradients(q, k, v)
            output = func_scaled_dot_product_attention(q, k, v)
            output.backward(grad_output)
    torch.cuda.synchronize() 

    list_t_forward = []
    list_t_backward = []
    for _ in range(n):
        ctx = create_autocast_context(mixed_precision)
        with ctx:
            reset_gradients(q, k, v)

            torch.cuda.synchronize()
            start_forward = timeit.default_timer()

            output = func_scaled_dot_product_attention(q, k, v)

            torch.cuda.synchronize()
            end_forward = timeit.default_timer()
            
            output.backward(grad_output)

            torch.cuda.synchronize()
            end_backward = timeit.default_timer()

        list_t_forward.append(end_forward - start_forward)
        list_t_backward.append(end_backward - end_forward)

    t_forward = sum(list_t_forward) / n
    t_backward = sum(list_t_backward) / n

    return t_forward, t_backward


def benchmark_forward(
    q: Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    k: Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    v: Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    w: int = 5,
    n: int = 100,
    mixed_precision: bool = False,
    func_scaled_dot_product_attention: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = scaled_dot_product_attention,
) -> float:
    for _ in range(w):
        ctx = create_autocast_context(mixed_precision)
        with ctx:
            output = func_scaled_dot_product_attention(q, k, v)
    torch.cuda.synchronize() 

    list_t_forward = []
    for _ in range(n):
        ctx = create_autocast_context(mixed_precision)
        with ctx:

            torch.cuda.synchronize()
            start_forward = timeit.default_timer()

            output = func_scaled_dot_product_attention(q, k, v)

            torch.cuda.synchronize()
            end_forward = timeit.default_timer()

        list_t_forward.append(end_forward - start_forward)

    t_forward = sum(list_t_forward) / n 
    return t_forward


def reset_gradients(
    q: torch.Tensor, 
    k: torch.Tensor, 
    v: torch.Tensor,
) -> None:
    q.grad = None
    k.grad = None
    v.grad = None


def create_autocast_context(
    mixed_precision: bool,
):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if mixed_precision else nullcontext()


def generate_data(
    d_model: int,
    context_length: int,
    batch_size: int = 8,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> tuple[
    Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    Float[torch.Tensor, "batch_size context_length d_model"]  # pyright: ignore
]:
    q = torch.randn(batch_size, context_length, d_model, requires_grad=True, device=device, dtype=dtype)
    k = torch.randn(batch_size, context_length, d_model, requires_grad=True, device=device, dtype=dtype)
    v = torch.randn(batch_size, context_length, d_model, requires_grad=True, device=device, dtype=dtype)
    grad_output = torch.randn(batch_size, context_length, d_model, device=device, dtype=dtype)
    return q, k, v, grad_output


if __name__ == "__main__":
    main_benchmark_multihead_self_attention(w=5, n=100, mixed_precision=False, use_compiled_attention=False)
    main_benchmark_multihead_self_attention(w=5, n=100, mixed_precision=False, use_compiled_attention=True)


# Results:
# Benchmarking Scaled Dot Product Attention with mixed_precision=False, use_compiled_attention=False
#  context_length  d_model  forward (s)  backward (s)  peak_memory (MB)
#             256       16     0.000219      0.000361         22.898438
#             256       32     0.000168      0.000324         23.523438
#             256       64     0.000166      0.000323         24.773438
#             256      128     0.000166      0.000322         27.273438
#            1024       16     0.000195      0.000561        114.843750
#            1024       32     0.000203      0.000589        117.343750
#            1024       64     0.000248      0.000599        122.343750
#            1024      128     0.000260      0.000678        132.343750
#            4096       16     0.005158      0.012735       1562.625000
#            4096       32     0.005208      0.012793       1572.625000
#            4096       64     0.005364      0.013063       1592.625000
#            4096      128     0.005820      0.013821       1632.625000
#            8192       16     0.020355      0.050458       6181.000000
#            8192       32     0.020235      0.050335       6201.000000
#            8192       64     0.020664      0.050805       6241.000000
#            8192      128     0.022357      0.053958       6321.000000
#           16384       16     0.080349      0.199499      24633.750000
#           16384       32     0.080460      0.199622      24673.750000
#           16384       64     0.081533      0.201338      24753.750000
#           16384      128     0.088708      0.215528      24913.750000

# Benchmarking Scaled Dot Product Attention with mixed_precision=False, use_compiled_attention=True
#  context_length  d_model  forward (s)  backward (s)  peak_memory (MB)
#             256       16     0.000142      0.000206          20.90625
#             256       32     0.000281      0.000254          21.53125
#             256       64     0.000162      0.000263          22.78125
#             256      128     0.000163      0.000236          25.28125
#            1024       16     0.000175      0.000304          82.87500
#            1024       32     0.000176      0.000309          85.37500
#            1024       64     0.000220      0.000388          90.37500
#            1024      128     0.000237      0.000462         100.37500
#            4096       16     0.001872      0.005160        1050.75000
#            4096       32     0.001874      0.005195        1060.75000
#            4096       64     0.002050      0.005461        1080.75000
#            4096      128     0.002506      0.006268        1120.75000
#            8192       16     0.008156      0.020339        4133.25000
#            8192       32     0.008061      0.020248        4153.25000
#            8192       64     0.008512      0.020741        4193.25000
#            8192      128     0.010270      0.024000        4273.25000
#           16384       16     0.027375      0.079335       16442.25000
#           16384       32     0.027475      0.079486       16482.25000
#           16384       64     0.028597      0.081251       16562.25000
#           16384      128     0.035974      0.096006       16722.25000