'''
Run:
uv run cs336_basics/experiment8_no_gating.py -c cs336_basics/config/config_train_tinystories.yaml
'''

import numpy as np
import torch
from cs336_basics.config.load_config import load_config

import wandb
import numpy as np
import os
import torch
from jaxtyping import Int, Float
from typing import Any
import time
import math
from cs336_basics.train_model.data_loading import data_loading_random_batch
from cs336_basics.train_model.adamw import AdamW 
from cs336_basics.train_model.cross_entropy import cross_entropy
from cs336_basics.train_model.checkpoint import save_checkpoint
from cs336_basics.train_model.gradient_clipping import gradient_clipping
from cs336_basics.train_model.learning_rate_schedule import learning_rate_schedule

import torch
import torch.nn as nn
from jaxtyping import Int, Float
from cs336_basics.transformer.embedding import Embedding
from cs336_basics.transformer.linear import Linear
from cs336_basics.transformer.rmsnorm import RMSnorm

import torch
import torch.nn as nn
from jaxtyping import Float
from cs336_basics.transformer.multihead_self_attention import MultiheadSelfattention
import torch 
import torch.nn as nn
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
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(
        self, 
        x: Float[torch.Tensor, "... in_features"], # pyright: ignore
    ) -> Float[torch.Tensor, "... in_features"]: # pyright: ignore
        
        # x_w1 = self.w1(x)
        # x_silu = torch.sigmoid(x_w1) * x_w1

        # return self.w2(x_silu * self.w3(x))
        x_w1 = self.w1(x)
        x_silu = torch.sigmoid(x_w1) * x_w1

        return self.w2(x_silu)

def compute_d_ff(d_model: int) -> int:

    d_ff_raw = 8 / 3 * d_model
    d_ff_round_down = int(d_ff_raw // 64 * 64)
    d_ff_round_up = d_ff_round_down + 64

    if abs(d_ff_round_up - d_ff_raw) > abs(d_ff_round_down - d_ff_raw) and d_ff_round_down != 0:
        return d_ff_round_down
    else:
        return d_ff_round_up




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

        self.ffn = PositionwiseFeedforward(d_model, d_ff, device=device, dtype=dtype)

        self.ln1 = RMSnorm(d_model, device=device, dtype=dtype)
        self.ln2 = RMSnorm(d_model, device=device, dtype=dtype)

    def forward(
        self,
        x: Float[torch.Tensor, "... seq_len d_model"],  # pyright: ignore
    ) -> Float[torch.Tensor, "... seq_len d_model"]:  # pyright: ignore
        
        x = self.attn(self.ln1(x)) + x
        return self.ffn(self.ln2(x)) + x

class TransformerLM(nn.Module):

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

    def forward(
        self,
        token_ids: Int[torch.Tensor, "... seq_len"],  # pyright: ignore
    ) -> Float[torch.Tensor, "... seq_len vocab_size"]:  # pyright: ignore

        x = self.token_embeddings(token_ids)

        for layer in self.layers:
            x = layer(x) 

        x = self.ln_final(x)

        return self.lm_head(x)
            

    
    
def train_model(
    config: dict[str, Any],
    wandb_project_name: str | None = None,
    wandb_run_name: str | None = None,
) -> torch.nn.Module:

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
        wandb_project_name,
        wandb_run_name,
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
    wandb_project_name: str,
    wandb_run_name: str,
) -> None:

    num_steps = round(
        config["total_tokens_processed"]
        / config["batch_size"]
        / config["context_length"]
    )
    
    # Initialize Weights & Biases (W&B) run 
    run = wandb.init(
        project=wandb_project_name,
        name=wandb_run_name,
        config=config,
    )

    # Training loop
    os.makedirs(config["checkpoints_dir"], exist_ok=True)
    start_time = time.perf_counter()
    for i in range(num_steps):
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

            save_checkpoint(
                model,
                optimizer,
                step,
                os.path.join(config["checkpoints_dir"], file_name),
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


if __name__ == "__main__":

    # Load configuration
    config = load_config()

    config["d_ff"]=2048
    config["d_model"]=512

    config["total_tokens_processed"] = 40960000 # 40000000
    config["checkpoint_step_interval"] = None
    config["val_performance_step_interval"] = 200
    config["learning_rate_schedule"]["Tw"] = 40
    config["learning_rate_schedule"]["Tc"] = 2500

    # learning rate list
    lrs_max_list = [
        0.002,
        0.0002,
    ]
    lrs_min_list = [
        0.0001,
        0.00001,
    ]

    # Train model
    config["wandb_project_name"] = "cs336_a1_no_gating_small_data"
    for lr_max, lr_min in zip(lrs_max_list, lrs_min_list):

        np.random.seed(42)  # For train_data_loading function
        torch.manual_seed(42)  # For model parameters initialization、
        
        config["learning_rate_schedule"]["lr_max"] = lr_max
        config["learning_rate_schedule"]["lr_min"] = lr_min

        config["checkpoints_dir"] = f"data/xxxcheckpoints_TinyStoriesV2-GPT4-train/lrs_{lr_max}_{lr_min}"
        config["wandb_run_name"] = f"lrs_{lr_max}_{lr_min}"
        model = train_model(config)