import torch.nn as nn
import torch
from jaxtyping import Float
from einops import einsum


class RMSNorm(nn.Module):

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.eps = eps
        self.d_model = d_model

    def forward(
        self,
        x: Float[torch.Tensor, "... sequence_length d_model"]):  # pyright: ignore

        in_dtype = x.dtype
        x = x.to(torch.float32)

        x = x / torch.sqrt(
            torch.sum(x.square(), dim=-1, keepdim=True) / self.d_model + self.eps
        )

        x = einsum(
            x, 
            self.weight, 
            "... d_model, d_model -> ... d_model",
        )

        return x.to(in_dtype)
     












