import torch
import torch.nn as nn
from jaxtyping import Float
from .rmsnorm import RMSNorm
from .multihead_self_attention import MultiheadSelfattention
from .positionwise_feedforward import PositionwiseFeedforward


class TransformerBlock(nn.Module):

    def __init__(
        self,   
        d_model: int,
        num_heads: int,
        d_ff: int | None = None,
        use_mask: bool = True,
        use_rope: bool = True,
        theta_rope: float | None = None,
        max_seq_len: int | None = None,
        device: torch.device | None = None, 
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiheadSelfattention(
            d_model, 
            num_heads, 
            use_mask=use_mask,
            use_rope=use_rope, 
            max_seq_len=max_seq_len, 
            theta_rope=theta_rope, 
            device=device, 
            dtype=dtype,
        )

        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = PositionwiseFeedforward(d_model, d_ff, device=device, dtype=dtype)

    def forward(
        self,
        x: Float[torch.Tensor, "... seq_len d_model"],  # pyright: ignore
    ) -> Float[torch.Tensor, "... seq_len d_model"]:  # pyright: ignore
        
        x = self.attn(self.ln1(x)) + x
        return self.ffn(self.ln2(x)) + x
        








