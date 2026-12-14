import torch 
from jaxtyping import Float, Int


def cross_entropy( 
    logits: Float[torch.Tensor, "... vocab_size"],  # pyright: ignore 
    targets: Int[torch.Tensor, "..."],  # pyright: ignore
) -> Float[torch.Tensor, ""]:  # pyright: ignore 
    
    logit_max = torch.max(logits, dim=-1, keepdim=True)[0]
    logits = logits - logit_max

    target_logits = torch.gather(logits, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    log_p = target_logits - torch.log(torch.sum(torch.exp(logits), dim=-1, keepdim=False))

    return -torch.mean(log_p)