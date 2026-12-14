'''
Run:
uv run cs336_basics/experiment2_tune_learning_rate.py
'''


from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class SGD(torch.optim.Optimizer):
 
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # Get state associated with p.
                t = state.get("t", 0) # Get iteration number from the state, or 0.
                grad = p.grad.data # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place.
                state["t"] = t + 1 # Increment iteration number.
        return loss

if __name__ == "__main__":

    print("\nlr=10:")

    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = SGD([weights], lr=10)
    for t in range(10):
        opt.zero_grad() # Reset the gradients for all learnable parameters.
        loss = (weights**2).mean() # Compute a scalar loss value.
        print(loss.cpu().item())
        loss.backward() # Run backward pass, which computes gradients.
        opt.step() # Run optimizer step

    print("\nlr=100:")

    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = SGD([weights], lr=100)
    for t in range(10):
        opt.zero_grad() # Reset the gradients for all learnable parameters.
        loss = (weights**2).mean() # Compute a scalar loss value.
        print(loss.cpu().item())
        loss.backward() # Run backward pass, which computes gradients.
        opt.step() # Run optimizer step

    print("\nlr=1000:")

    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = SGD([weights], lr=1000)
    for t in range(10):
        opt.zero_grad() # Reset the gradients for all learnable parameters.
        loss = (weights**2).mean() # Compute a scalar loss value.
        print(loss.cpu().item())
        loss.backward() # Run backward pass, which computes gradients.
        opt.step() # Run optimizer step


### results:

# lr=10:(training speed is bad)
# 24.54863929748535
# 15.711129188537598
# 11.581572532653809
# 9.061345100402832
# 7.339688777923584
# 6.085443019866943
# 5.132264614105225
# 4.385666370391846
# 3.787367582321167
# 3.29921817779541

# lr=100:
# 24.906105041503906
# 24.906103134155273
# 4.273210525512695
# 0.1022675633430481
# 1.666895724538643e-16
# 1.8578586159372165e-18
# 6.256063907966582e-20
# 3.7267806627074046e-21
# 3.197073009921136e-22
# 3.552303765082634e-23

# lr=1000:(training stability is bad)
# 24.914596557617188
# 8994.169921875
# 1553434.75
# 172802992.0
# 13997042688.0
# 883373703168.0
# 45349519491072.0
# 1951130493911040.0
# 7.19145029074944e+16
# 2.309254518916776e+18
