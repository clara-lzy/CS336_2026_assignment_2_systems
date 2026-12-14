import torch
from jaxtyping import Float, Bool
from einops import einsum
import math
from .softmax import softmax


def scaled_dot_product_attention(
    q: Float[torch.Tensor, "... q_seq d_k"],  # pyright: ignore
    k: Float[torch.Tensor, "... k_seq d_k"],  # pyright: ignore
    v: Float[torch.Tensor, "... k_seq d_v"],  # pyright: ignore
    mask_matrix: Bool[torch.Tensor, "q_seq k_seq"] | None = None,  # pyright: ignore
) -> Float[torch.Tensor, "... q_seq d_v"]: # pyright: ignore

    logits = einsum(q, k, "... q_seq d_k, ... k_seq d_k -> ... q_seq k_seq") / math.sqrt(k.shape[-1])

    if mask_matrix is not None:
        logits = torch.where(
            mask_matrix, 
            logits, 
            torch.full_like(logits,float("-inf"))
        )

    p = softmax(logits,-1)

    return einsum(p, v, "... q_seq k_seq, ... k_seq d_v -> ... q_seq d_v") 

        
        
        
