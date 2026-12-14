import torch
import torch.nn as nn
from jaxtyping import Int, Float


class Embedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int, # vocab_size
        embedding_dim: int, # d_model
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.weight: Float[torch.Tensor, "vocab_size d_model"] = nn.Parameter(  # pyright: ignore
            torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        )

        nn.init.trunc_normal_(
            self.weight,
            mean=0,
            std=1,
            a=-3,
            b=3,
        )

    def forward(
        self,
        token_ids: Int[torch.Tensor, "... sequence_length"],  # pyright: ignore
    )  -> Float[torch.Tensor, "... sequence_length d_model"]:  # pyright: ignore

        token_ids = token_ids.long()

        return self.weight[token_ids]











