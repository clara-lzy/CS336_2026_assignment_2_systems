import torch
from jaxtyping import Int
from collections.abc import Iterator
from ..transformer.softmax import softmax


@torch.no_grad()
def decoding(
    token_ids: Int[torch.Tensor, "seq_len"],  # Prompt # pyright: ignore
    max_num_generated_token_ids: int,  # Maximum number of tokens to generate.
    id_endoftext: int,  #  ID of token <|endoftext|>
    T: float,  # Softmax temperature.
    top_p: float,  # Top-p sampling probability.
    model: torch.nn.Module,
) -> Iterator[int]:

    if T <= 0:
        raise ValueError(f"T must be greater than 0, but got {T}")
    
    if not (0 < top_p <= 1):
        raise ValueError(f"top_p must be in the range (0, 1], but got {top_p}")

    if max_num_generated_token_ids <= 0:
        raise ValueError(
            f"max_num_generated_token_ids must be greater than 0, "
            f"but got {max_num_generated_token_ids}"
        )
    
    token_ids = token_ids.clone()

    model.eval()
    for _ in range(max_num_generated_token_ids):
        logits = model(token_ids)[-1,:]

        ### Temperature scaling
        p_distribution = softmax(logits / T, dimension=-1)

        ### Top-p sampling
        sorted_p_distribution, sorted_p_indexes = torch.sort(p_distribution, dim=-1, descending=True)

        p_accum = 0.0
        truncated_pos = p_distribution.shape[-1]
        for j, p in enumerate(sorted_p_distribution):
            if p_accum >= top_p:
                truncated_pos = j
                break
            p_accum += p

        top_p_indexes = sorted_p_indexes[:truncated_pos]
        top_p_distribution = sorted_p_distribution[:truncated_pos]

        # Next token sampling
        sample_index = torch.multinomial(top_p_distribution, 1).item()
        next_token_id = top_p_indexes[sample_index].unsqueeze(0)
        
        if next_token_id.item() == id_endoftext:
            break

        # Concatenation
        token_ids = torch.cat([token_ids, next_token_id], dim=-1)

        yield next_token_id.item()