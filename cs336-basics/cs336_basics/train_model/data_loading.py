from jaxtyping import Int
import torch
import numpy as np
from collections.abc import Iterable


def data_loading_random_batch(
    token_ids: Int[np.ndarray, "input_sequence"],  # pyright: ignore
    batch_size: int,
    context_length: int,
    device: str | None = None,
) -> tuple[
    Int[torch.Tensor, "batch_size context_length"],  # Model input # pyright: ignore
    Int[torch.Tensor, "batch_size context_length"],  # Model output # pyright: ignore
]:
    len_token_ids = token_ids.shape[0]
    if len_token_ids <= context_length:
        raise ValueError(
            f"token_ids length ({len_token_ids}) must be greater than "
            f"context_length ({context_length})"
        )

    random_indexes = np.random.randint(0, len_token_ids - context_length, (batch_size,), dtype=np.int64)
    offsets = np.arange(context_length + 1)
    index_matrix = random_indexes[:, None] + offsets[None, :]  

    batch_ids = torch.tensor(
        token_ids[index_matrix],
        dtype=torch.long,
        device=device,
    ) # shape: (batch_size, context_length + 1)

    return batch_ids[:, :-1], batch_ids[:, 1:]


def data_loading_all_batches(
    token_ids: Int[np.ndarray, "input_sequence"],  # pyright: ignore
    batch_size: int,
    context_length: int,
    hop: int | None=None,
    device: str | None = None,
) -> Iterable[
    tuple[
        Int[torch.Tensor, "batch context_length"],  # pyright: ignore
        Int[torch.Tensor, "batch context_length"],  # pyright: ignore
    ]
]:
    len_token_ids = token_ids.shape[0]
    if len_token_ids <= context_length:
        raise ValueError(
            f"token_ids length ({len_token_ids}) must be greater than "
            f"context_length ({context_length})"
        )

    window_len = context_length + 1
    if hop is None:
        hop = window_len // 2

    num_seqs = (len_token_ids - window_len) // hop + 1
    num_batches = num_seqs // batch_size + bool(num_seqs % batch_size)

    start_indexes = np.arange(num_seqs) * hop
    offsets = np.arange(window_len)

    for batch_index in range(num_batches):

        start = batch_index * batch_size
        end = num_seqs if batch_index + 1 == num_batches else start + batch_size
        batch_start_indexes = start_indexes[start:end]
        index_matrix = batch_start_indexes[:, None] + offsets[None, :]

        batch_ids = torch.tensor(
            token_ids[index_matrix],
            dtype=torch.long,
            device=device,
        ) # shape: (batch_size_current, context_length + 1)
        
        yield batch_ids[:, :-1], batch_ids[:, 1:]