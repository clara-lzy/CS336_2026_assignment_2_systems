import torch.nn as nn
import torch
from einops import einsum
from jaxtyping import Float, Int


class RotaryPositionalEmbedding(nn.Module):
    
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ):
        super().__init__()

        if d_k % 2 != 0:
            raise ValueError("d_k must be even for RotaryPositionalEmbedding")

        self.register_buffer(
            "rotation_matrix",
            torch.empty(2, max_seq_len, d_k//2, device=device),
            persistent=False,
        )

        angle = einsum(
            torch.arange(0, max_seq_len, device=device),
            1/torch.pow(theta, (torch.arange(1, d_k//2+1, device=device) - 1) / (d_k/2)),
            "i, j -> i j",
        )

        self.rotation_matrix[0] = torch.sin(angle)
        self.rotation_matrix[1] = torch.cos(angle)

    def forward(
        self, 
        x: Float[torch.Tensor, "... sequence d_k"],  # pyright: ignore
        token_positions: Int[torch.Tensor, "... sequence"],  # pyright: ignore
    ) -> Float[torch.Tensor, "... sequence d_k"]:  # pyright: ignore
        
        x_even = x[...,::2]
        x_odd = x[...,1::2]

        sin = self.rotation_matrix[0][token_positions]
        cos = self.rotation_matrix[1][token_positions]

        y = torch.empty_like(x)
        y[...,::2] = x_even * cos - x_odd * sin
        y[...,1::2] = x_even * sin + x_odd * cos

        return y

