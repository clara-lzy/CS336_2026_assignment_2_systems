import math
import torch
import torch.nn as nn
from einops import einsum 
from jaxtyping import Float


class Linear(nn.Module):

    def __init__(
        self,
        in_features: int, 
        out_features: int, 
        device: torch.device | None = None, 
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.weight: Float[torch.Tensor, "out_features in_features"] = nn.Parameter( # pyright: ignore
            torch.empty(out_features, in_features, device=device, dtype=dtype)
        )

        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(
            self.weight,
            mean=0,
            std=std,
            a=-3 * std,
            b=3 * std,
        )

    def forward(
        self, 
        x: Float[torch.Tensor, "... in_features"], # pyright: ignore
    ) -> Float[torch.Tensor, "... out_features"]: # pyright: ignore
        return einsum(
            x,
            self.weight,
            "... in_features, out_features in_features -> ... out_features"
        )
        



