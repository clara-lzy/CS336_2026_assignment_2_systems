import torch
from collections.abc import Iterable
from typing import Any
import math


class AdamW(torch.optim.Optimizer):

    def __init__(
        self, 
        params: Iterable[torch.nn.Parameter | dict[str, Any]],  # params can be an iterable of parameters or an iterable of parameter groups. When using parameter groups (dict[str, Any]), each dictionary must contain a "params" key that maps to an iterable of parameters.
        lr: float = 0.001, 
        betas: tuple[float, float] = (0.9, 0.999), 
        eps: float = 1e-8, 
        weight_decay: float = 0.01
    ):
        
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):

        for group in self.param_groups:

            lr = group["lr"]
            wd = group["weight_decay"]
            beta_1, beta_2 = group["betas"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad.to(torch.float32) 

                state = self.state[p]
                if len(state) == 0:
                    state["m"] = torch.zeros_like(grad)
                    state["v"] = torch.zeros_like(grad)
                    state["t"] = 1

                m = beta_1 * state["m"] +(1 - beta_1) * grad
                v = beta_2 * state["v"] +(1 - beta_2) * grad * grad
                t = state["t"]

                p.mul_(1 - lr * wd)
                p.sub_(
                    lr
                    * m / (1 - beta_1 ** t)
                    / ((torch.sqrt(v) + eps) / math.sqrt(1 - beta_2 ** t))
                )

                state["m"] = m
                state["v"] = v
                state["t"] = t + 1




                









                


            

