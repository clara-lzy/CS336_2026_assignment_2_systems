import math
import torch
from jaxtyping import Float
from einops import einsum


class FlashAttention2Torch(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        Q: Float[torch.Tensor, "batch_size seq_len_q d_model"], # pyright: ignore
        K: Float[torch.Tensor, "batch_size seq_len_k d_model"], # pyright: ignore
        V: Float[torch.Tensor, "batch_size seq_len_k d_model"], # pyright: ignore
        is_causal: bool = False,
    ) -> Float[torch.Tensor, "batch_size seq_len_q d_model"]: # pyright: ignore
        
        B_q, B_k = 16, 16

        seq_len_q, seq_len_k = Q.shape[-2], K.shape[-2]
        d_model = Q.shape[-1]
        device = Q.device

        batch_size = Q.shape[0]
        num_blocks_q = math.ceil(seq_len_q / B_q)
        num_blocks_k = math.ceil(seq_len_k / B_k)

        O_collect = torch.empty((batch_size, seq_len_q, d_model), device=device)
        L_collect = torch.empty((batch_size, seq_len_q), device=device)
        for i in range(num_blocks_q):
            T_q = Q[:,i*B_q:(i+1)*B_q,:]
            O = torch.zeros(batch_size, B_q, d_model, device=device)
            l = torch.zeros(batch_size, B_q, device=device)
            m = torch.full((batch_size, B_q,),-torch.inf, device=device)
            for j in range(num_blocks_k):
                T_k = K[:,j*B_k:(j+1)*B_k,:]
                T_v = V[:,j*B_k:(j+1)*B_k,:]
                S = einsum(
                    T_q,
                    T_k,
                    "batch_size B_q d_model, batch_size B_k d_model -> batch_size B_q B_k"
                ) / math.sqrt(d_model)
                S_rowmax,_ = torch.max(S, dim=-1)
                m_last = m
                m = torch.maximum(m_last, S_rowmax)
                P = torch.exp(S - m[..., None])
                l = torch.exp(m_last - m) * l + torch.sum(P, dim=-1)
                O = (
                    torch.diag_embed(torch.exp(m_last - m)) @ O 
                    + einsum(
                    P,
                    T_v,
                    "batch_size B_q B_k, batch_size B_k d_model -> batch_size B_q d_model"
                    )
                )
            O = torch.linalg.inv(torch.diag_embed(l)) @ O
            L = m + torch.log(l)
            O_collect[:,i*B_q:(i+1)*B_q,:] = O
            L_collect[:,i*B_q:(i+1)*B_q] = L

        ctx.save_for_backward(L_collect, Q, K, V, O_collect)
        ctx.IS_CAUSAL = is_causal
        ctx.scale = 1 / math.sqrt(d_model)
        ctx.N_QUERIES = seq_len_q
        ctx.device = device
        ctx.output_dtype = O_collect.dtype

        return O_collect
    
    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        dO: Float[torch.Tensor, "batch_size seq_len_q d_model"], # pyright: ignore
    ) -> tuple[
        Float[torch.Tensor, "batch_size seq_len_q d_model"], # pyright: ignore
        Float[torch.Tensor, "batch_size seq_len_k d_model"], # pyright: ignore
        Float[torch.Tensor, "batch_size seq_len_k d_model"], # pyright: ignore
        None,
    ]:
        return backward_func(
            dO,
            *ctx.saved_tensors,
            ctx.IS_CAUSAL,
            ctx.scale,
            ctx.N_QUERIES,
            ctx.device,
            ctx.output_dtype
        )


@torch.compile
def backward_func(
    dO,
    L, Q, K, V, O,
    IS_CAUSAL,
    scale,
    N_QUERIES,
    device,
    output_dtype,
):
    D = torch.sum(O * dO, dim=-1, dtype=torch.float32)

    S = einsum(
            Q,
            K,
            "batch_size seq_len_q d_model, batch_size seq_len_k d_model -> batch_size seq_len_q seq_len_k",
    ) * scale

    P = torch.exp(S - L[...,None])

    if IS_CAUSAL:
        K_index = torch.arange(N_QUERIES, device=device)
        Q_index = torch.arange(N_QUERIES, device=device)
        mask = Q_index[:,None]>=K_index[None,:]
        P = torch.where(mask, P, 0)

    dV = einsum(
        P.to(output_dtype),
        dO,
        "batch_size seq_len_q seq_len_k, batch_size seq_len_q d_model -> batch_size seq_len_k d_model"
    )

    dP = einsum(
        dO,
        V,
        "batch_size seq_len_q d_model, batch_size seq_len_k d_model -> batch_size seq_len_q seq_len_k"
    )
    dS = (P * (dP - D[...,None])).to(output_dtype)

    dQ = (
        einsum(
            dS,
            K,
            "batch_size seq_len_q seq_len_k, batch_size seq_len_k d_model -> batch_size seq_len_q d_model",
        ) * scale
    ).to(output_dtype)

    dK = (
        einsum(
            dS,
            Q,
            "batch_size seq_len_q seq_len_k, batch_size seq_len_q d_model -> batch_size seq_len_k d_model",
        ) * scale
    ).to(output_dtype)

    return dQ, dK, dV, None
