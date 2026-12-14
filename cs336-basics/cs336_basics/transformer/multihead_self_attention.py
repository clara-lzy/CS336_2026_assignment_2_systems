import torch
import torch.nn as nn
from jaxtyping import Float, Int
from einops import rearrange
from .scaled_dot_product_attention import scaled_dot_product_attention
from .rope import RotaryPositionalEmbedding
from .linear import Linear


class MultiheadSelfattention(nn.Module):
    def __init__(
    self,
    d_model: int,
    num_heads: int,
    use_mask: bool = True,
    use_rope: bool = True,
    theta_rope: float | None = None,
    max_seq_len: int | None = None,
    device: torch.device | None = None, 
    dtype: torch.dtype | None = None,
    ):
        super().__init__()

        if use_mask or use_rope:
            assert max_seq_len is not None, (
                "max_seq_len is required when use_mask=True or use_rope=True"
            )

        assert d_model % num_heads == 0, f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        self.use_rope = use_rope
        if self.use_rope:
            assert theta_rope is not None, "theta is required when use_rope=True"
            self.rope = RotaryPositionalEmbedding(theta_rope, self.d_k, max_seq_len, device=device)

        self.register_buffer(
            "mask_matrix",
            torch.tril(torch.ones(max_seq_len,max_seq_len,device=device)).bool() if use_mask else None,
            persistent=False,
        )

        self.k_proj = Linear(d_model,d_model, device=device, dtype=dtype)
        self.q_proj = Linear(d_model,d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model,d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model,d_model, device=device, dtype=dtype)

    def forward(
        self,
        x: Float[torch.Tensor, "... seq_len d_model"],  # pyright: ignore
        token_positions: Int[torch.Tensor, "... sequence"] | None = None  # pyright: ignore
    ) -> Float[torch.Tensor, "... seq_len d_model"]:  # pyright: ignore

        seq_len = x.shape[-2]

        k = rearrange(
            self.k_proj(x), 
            "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k",
            num_heads = self.num_heads,
            d_k = self.d_k,
        )

        q = rearrange(
            self.q_proj(x), 
            "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k",
            num_heads = self.num_heads,
            d_k = self.d_k,
        )

        if self.use_rope:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            k = self.rope(k, token_positions)
            q = self.rope(q, token_positions)
        
        v = rearrange(
            self.v_proj(x), 
            "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k",
            num_heads = self.num_heads,
            d_k = self.d_k,
        )
        
        mask_matrix = self.mask_matrix[:seq_len,:seq_len] if self.mask_matrix is not None else None
        y = scaled_dot_product_attention(q, k, v, mask_matrix)
 
        return self.output_proj(rearrange(y, "... num_heads seq_len d_k -> ... seq_len (num_heads d_k)"))




        




        

        