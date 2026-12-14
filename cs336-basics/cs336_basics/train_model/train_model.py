import wandb
import numpy as np
import os
import torch
from jaxtyping import Int, Float
from typing import Any
import time
import math
from ..transformer.transformer_lm import TransformerLM
from .data_loading import data_loading_random_batch
from .adamw import AdamW 
from .cross_entropy import cross_entropy
from .checkpoint import save_checkpoint, load_checkpoint
from .gradient_clipping import gradient_clipping
from .learning_rate_schedule import learning_rate_schedule
import time


def train_model(config: dict[str, Any]) -> torch.nn.Module:

    # Load dataset
    data_train =  load_dataset_memmap(config["train_data_dir"])
    data_val =  load_dataset_memmap(config["val_data_dir"])

    # Initialize model and optimizer
    model = initialize_model(config["model"], config["context_length"])
    optimizer = initialize_optimizer(config["optimizer"], model)

    # Training loop
    training_loop(
        data_train,
        data_val,
        model,
        optimizer,
        config,
    )

    return model


def load_dataset_memmap(
        dataset_dir: str,
) -> Int[np.ndarray, "seq_len"]:  # pyright: ignore
    return np.memmap(
        os.path.join(dataset_dir, "token_ids.bin"), 
        dtype=np.uint16, 
        mode="r",
    )


def initialize_model(config: dict[str, Any], context_length) -> torch.nn.Module:
    return TransformerLM(  
        config["num_layers"],
        config["vocab_size"], 
        config["d_model"],
        config["num_heads"],
        context_length,
        config["theta_rope"],
        config["d_ff"],
        config["use_mask"],
        config["device"], 
        dtype = None if config["dtype"] is None else getattr(torch, config["dtype"]),
    )


def initialize_optimizer(
    config: dict[str, Any],
    model: torch.nn.Module,
) -> torch.optim.Optimizer:
    return AdamW(
        model.parameters(),
        config["lr"], 
        config["betas"], 
        config["eps"], 
        config["weight_decay"],
    )


def training_loop(
    data_train: Int[np.ndarray, "seq_len"],  # pyright: ignore
    data_val: Int[np.ndarray, "seq_len"],  # pyright: ignore
    model: torch.nn.Module, 
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
) -> None:

    num_steps = round(
        config["total_tokens_processed"]
        / config["batch_size"]
        / config["context_length"]
    )

    # Resume training from the checkpoint if provided
    if config["resume_from_checkpoint_filepath"] is not None:
        step_last, wandb_run_id, elapsed_time_last = load_checkpoint(
            config["resume_from_checkpoint_filepath"],
            model,
            optimizer,
        )
        step_start = step_last +  1
    else:
        step_start = 1
        wandb_run_id = None
        elapsed_time_last = 0
    
    # Initialize Weights & Biases (W&B) run 
    run = wandb.init(
        project=config["wandb_project_name"],
        name=config["wandb_run_name"],
        id=wandb_run_id,
        resume="allow",
        config=config,
    )
    if wandb_run_id is None:
        wandb_run_id = run.id

    # Training loop
    os.makedirs(config["checkpoints_dir"], exist_ok=True)
    start_time = time.perf_counter() - elapsed_time_last
    for i in range(step_start - 1, num_steps):
        step = i + 1

        optimizer.zero_grad()
        loss = run_model(
            model, 
            data_train,
            config["batch_size"],
            config["context_length"],
            config["model"]["device"],
            mode="train",
        )
        loss.backward()

        if config["gradient_clipping"]["l2_norm_max"] is not None:
            gradient_clipping(
                model.parameters(), 
                config["gradient_clipping"]["l2_norm_max"],
            )

        if config["optimizer"]["lr"] is None:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate_schedule(
                    step, 
                    config["learning_rate_schedule"]["lr_max"],
                    config["learning_rate_schedule"]["lr_min"], 
                    config["learning_rate_schedule"]["Tw"], 
                    config["learning_rate_schedule"]["Tc"],
                )

        optimizer.step()

        train_perplexity = safe_perplexity(loss.item())
        if not ((config["val_performance_step_interval"] is not None and step % config["val_performance_step_interval"] == 0) or step == num_steps):
            print(f"Step [{step}/{num_steps}] | Train Loss: {loss.item():.4f} | Train Perplexity: {train_perplexity:.4f}")

        else:
            val_loss = run_model(
                model, 
                data_val,
                config["batch_size"],
                config["context_length"],
                config["model"]["device"],
                mode="val",
            )
            val_perplexity = safe_perplexity(val_loss.item())

            if "cuda" in config["model"]["device"]:
                torch.cuda.synchronize()
            elapsed_time = time.perf_counter() - start_time

            run.log({
                "step": step,
                "time_seconds": elapsed_time,
                "val_loss": val_loss.item(),
                "val_perplexity": val_perplexity,
            })

            print(f"Step [{step}/{num_steps}] | Train Loss: {loss.item():.4f} | Train Perplexity: {train_perplexity:.4f} | Val Loss: {val_loss.item():.4f} | Val Perplexity: {val_perplexity:.4f} | Time: {elapsed_time:.2f}s")

        if (config["checkpoint_step_interval"] is not None and step % config["checkpoint_step_interval"] == 0) or step == num_steps:
            if step == num_steps:
                file_name = "checkpoint_final.pth"
            else:
                file_name = f"checkpoint_step_{step}.pth"

            if "cuda" in config["model"]["device"]:
                torch.cuda.synchronize()
            elapsed_time = time.perf_counter() - start_time
            
            save_checkpoint(
                model,
                optimizer,
                step,
                os.path.join(config["checkpoints_dir"], file_name),
                wandb_run_id,
                elapsed_time,
            ) 

    run.finish()
    

def run_model(
    model: torch.nn.Module,
    data: Int[np.ndarray, "seq_len"],  # pyright: ignore
    batch_size: int,
    context_length: int,
    device: str | None = None,
    mode: str = "train", # Or "val"
) -> Float[torch.Tensor, ""]:  # pyright: ignore :

    batch_ids_input, batch_ids_output = data_loading_random_batch(
        data, 
        batch_size, 
        context_length, 
        device=device,
    )

    if mode == "train":
        model.train()
        logits = model(batch_ids_input)
        return cross_entropy(logits, batch_ids_output)

    elif mode == "val":
        model.eval()
        with torch.no_grad():
            logits = model(batch_ids_input)
            return cross_entropy(logits, batch_ids_output)
        
    else:
        raise ValueError(f"Unknown mode: {mode}")


def safe_perplexity(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")