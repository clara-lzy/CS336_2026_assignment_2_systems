import torch 
import torch.nn as nn
from .linear import Linear
from jaxtyping import Float


class PositionwiseFeedforward(nn.Module):

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        device: torch.device | None = None, 
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        if d_ff is None:
            d_ff = compute_d_ff(d_model)

        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(
        self, 
        x: Float[torch.Tensor, "... in_features"], # pyright: ignore
    ) -> Float[torch.Tensor, "... in_features"]: # pyright: ignore
        
        x_w1 = self.w1(x)
        x_silu = torch.sigmoid(x_w1) * x_w1

        return self.w2(x_silu * self.w3(x))


def compute_d_ff(d_model: int) -> int:

    d_ff_raw = 8 / 3 * d_model
    d_ff_round_down = int(d_ff_raw // 64 * 64)
    d_ff_round_up = d_ff_round_down + 64

    if abs(d_ff_round_up - d_ff_raw) > abs(d_ff_round_down - d_ff_raw) and d_ff_round_down != 0:
        return d_ff_round_down
    else:
        return d_ff_round_up


