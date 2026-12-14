from jaxtyping import Float
import torch


def softmax(
    x: Float[torch.Tensor, "... d_k"],  # pyright: ignore
    dimension: int,
) -> Float[torch.Tensor, "... d_k"]:  # pyright: ignore

    x_max = torch.max(x, dim=dimension, keepdim=True)[0]
    exp_x = torch.exp(x - x_max)

    return exp_x / torch.sum(exp_x, dim=dimension, keepdim=True)
    