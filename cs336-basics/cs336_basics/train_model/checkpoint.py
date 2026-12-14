import torch
import os
import typing


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,  # Minimum iteration is 1 (not 0)
    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    wandb_run_id: str | None = None,
    elapsed_time: float | None = None,
) -> None:
    
    state = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "iteration_number": iteration,
        "wandb_run_id": wandb_run_id,
        "elapsed_time": elapsed_time,
    }

    torch.save(state, out)


def load_checkpoint(
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[int, str | None, float | None] | None:

    state = torch.load(src)

    model.load_state_dict(state["model_state"])

    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer_state"])
        return state["iteration_number"], state["wandb_run_id"], state["elapsed_time"]
