import torch
import torch.nn as nn
from jaxtyping import Int, Float
from torch.utils.checkpoint import checkpoint
from cs336_basics.transformer.transformer_block import TransformerBlock
from cs336_basics.transformer.embedding import Embedding
from cs336_basics.transformer.rmsnorm import RMSnorm
from cs336_basics.transformer.linear import Linear


class TransformerLM_minimize_memory(nn.Module):

    def __init__(
        self,  
        num_layers: int,
        vocab_size: int, 
        d_model: int,
        num_heads: int,
        context_length: int,
        theta_rope: float,
        d_ff: int | None = None,
        use_mask: bool = True,
        device: torch.device | None = None, 
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.num_layers = num_layers

        self.context_length = context_length

        self.token_embeddings = Embedding(vocab_size,d_model,device,dtype)

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                max_seq_len=context_length,
                theta_rope=theta_rope,
                use_mask=use_mask,
                device=device,
                dtype=dtype
                ) 
                for _ in range(num_layers)
            ]
        ) 

        self.ln_final = RMSnorm(d_model, device=device, dtype=dtype)

        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def checkpoint_func(
        self, 
        x: Float[torch.Tensor, "... seq_len d_model"],  # pyright: ignore
        n: int | None = None,
    )-> Float[torch.Tensor, "... seq_len d_model"]:  # pyright: ignore
        if n is None:
            n = self.num_layers - 1
            if n < 0:
                raise ValueError("No layers to checkpoint.")
        def func(x):
            if n > 0:
                x = self.checkpoint_func(x,n-1)
            return self.layers[n](x)
        return checkpoint(func, x, use_reentrant=False)

    def forward(
        self,
        token_ids: Int[torch.Tensor, "... seq_len"],  # pyright: ignore
    ) -> Float[torch.Tensor, "... seq_len vocab_size"]:  # pyright: ignore

        x = self.token_embeddings(token_ids)

        x = self.checkpoint_func(x)

        x = self.ln_final(x)

        return self.lm_head(x)