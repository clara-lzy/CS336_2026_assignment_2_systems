import triton
import triton.language as tl
import torch
import math
from jaxtyping import Float
from einops import einsum


class FlashAttention2(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        Q: Float[torch.Tensor, "batch_size seq_len_q d_model"], # pyright: ignore
        K: Float[torch.Tensor, "batch_size seq_len_k d_model"], # pyright: ignore
        V: Float[torch.Tensor, "batch_size seq_len_k d_model"], # pyright: ignore
        IS_CAUSAL: bool = False,
    ) -> Float[torch.Tensor, "batch_size seq_len_q d_model"]: # pyright: ignore

        Q_TILE_SIZE = 16
        K_TILE_SIZE = 16

        output_dtype = Q.dtype
        device = Q.device
        batch_size, N_QUERIES, D = Q.shape
        N_KEYS = K.shape[-2]

        scale = 1/math.sqrt(D)

        L = torch.empty(Q.shape[:2], dtype=torch.float32, device=device)
        O = torch.empty(Q.shape, dtype=output_dtype, device=device)

        stride_qb, stride_qq, stride_qd  = Q.stride()
        stride_kb, stride_kk, stride_kd = K.stride()
        stride_vb, stride_vk, stride_vd = V.stride()
        stride_ob, stride_oq, stride_od = O.stride()
        stride_lb, stride_lq = L.stride()

        num_blocks_Q = triton.cdiv(N_QUERIES, Q_TILE_SIZE)
        flash_fwd_kernel[(num_blocks_Q,batch_size)](
            Q, K, V,
            O, L,
            stride_qb, stride_qq, stride_qd,
            stride_kb, stride_kk, stride_kd,
            stride_vb, stride_vk, stride_vd,
            stride_ob, stride_oq, stride_od,
            stride_lb, stride_lq,
            N_QUERIES, N_KEYS,
            scale,
            D,
            Q_TILE_SIZE,
            K_TILE_SIZE,
            IS_CAUSAL,
        )

        ctx.IS_CAUSAL = IS_CAUSAL
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.scale = scale
        ctx.N_QUERIES = N_QUERIES
        ctx.device = device
        ctx.output_dtype = output_dtype
        return O
    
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


@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1,0),
    )

    K_block_ptr = tl.make_block_ptr(
        base = K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0,0),
        block_shape=(K_TILE_SIZE, D),
        order=(1,0)
    )

    V_block_ptr = tl.make_block_ptr(
        base = V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0,0),
        block_shape=(K_TILE_SIZE, D),
        order=(1,0),
    )

    O_block_ptr = tl.make_block_ptr(
        base = O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1,0),
    )

    L_block_ptr = tl.make_block_ptr(
        base = L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    Q_block = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")

    O = tl.full((Q_TILE_SIZE, D), 0, dtype=tl.float32)
    l = tl.full((Q_TILE_SIZE,), 0, dtype=tl.float32)
    m = tl.full((Q_TILE_SIZE,), float('-inf'), dtype=tl.float32)

    for i in range(tl.cdiv(N_KEYS,K_TILE_SIZE)):
        K_block = tl.load(K_block_ptr, boundary_check=(0,), padding_option="zero")
        S = tl.dot(Q_block, tl.trans(K_block)) * scale

        K_index = i * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
        mask = (K_index < N_KEYS)[None,:]
        if IS_CAUSAL:
            Q_index = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            mask = mask & (Q_index[:,None]>=K_index[None,:])
        S = tl.where(mask, S, -1e6)

        S_rowmax = tl.max(S, axis=-1)
        m_last = m
        m = tl.maximum(m_last, S_rowmax)

        P = tl.exp(S - m[:,None])

        l = tl.exp(m_last - m) * l + tl.sum(P, axis=-1)

        V_block = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")
        O = tl.dot(P.to(V_block.dtype), V_block, acc=tl.exp(m_last - m)[:,None] * O)

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE,0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE,0))
        

    O = (1/l)[:,None] * O
    tl.store(O_block_ptr, O.to(O_block_ptr.type.element_ty), boundary_check=(0,1))

    L = m + tl.log(l)
    tl.store(L_block_ptr, L, boundary_check=(0,))