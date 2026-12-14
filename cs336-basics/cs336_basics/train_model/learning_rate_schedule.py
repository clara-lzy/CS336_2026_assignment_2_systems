import math


def learning_rate_schedule(
    t: int,  # Iteration number to get learning rate for
    lr_max: float,  # The maximum learning rate for cosine learning rate schedule (with warmup)
    lr_min: float,  # The minimum / final learning rate for the cosine learning rate schedule (with warmup).
    Tw: int,  # The number of iterations to linearly warm-up the learning rate.
    Tc: int,  # The number of cosine annealing iterations.
) -> float:
    
    if t < Tw:
        lr_t = lr_max * t / Tw
    elif t > Tc:
        lr_t = lr_min
    else:
        lr_t = lr_min + 1 / 2 * (
            (1 + math.cos(math.pi * (t - Tw) / (Tc - Tw)))
            * (lr_max - lr_min)
        )

    return lr_t
