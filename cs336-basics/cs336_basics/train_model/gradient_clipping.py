from collections.abc import Iterable
import torch


def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter],
    l2_norm_max: float,
) -> None:

    parameters = list(parameters)

    sum_squares = torch.tensor(0, dtype=torch.float32, device=parameters[0].device)
    for param in parameters:
        if param.grad is None:
            continue
        sum_squares += torch.sum(param.grad.float() * param.grad.float())
    g_l2_norm = torch.sqrt(sum_squares)

    if g_l2_norm > l2_norm_max:
        for param in parameters:
            if param.grad is None:
                continue
            param.grad.mul_(l2_norm_max / (g_l2_norm + 1e-6))
    

  