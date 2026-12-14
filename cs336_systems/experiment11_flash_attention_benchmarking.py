'''
uv run python cs336_systems/experiment11_flash_attention_benchmarking.py
'''


import torch
import triton
from jaxtyping import Float
import pandas as pd
from cs336_systems.flash_attention_2.flash_attention_2_triton import FlashAttention2
from cs336_basics.transformer.scaled_dot_product_attention import scaled_dot_product_attention


device = "cuda"
batch_size = 1
list_d_model = [16 * (2 ** i) for i in range(0, 4)] # [16, 32, 64, 128]
list_context_length = [128 * (2 ** i) for i in range(0, 10)] # [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
list_dtype = [torch.float16, torch.float32]


def benchmark() -> None:

    results = []
    for dtype in list_dtype:
        for d_model in list_d_model:
            for context_length in list_context_length:

                Q, K, V, dO = generate_data(d_model, context_length, batch_size, device, dtype)

                time_fwd_flash_atten = wrapper(FlashAttention2.apply, Q, K, V, mask=True, timing_what="forward")
                time_bwd_flash_atten = wrapper(FlashAttention2.apply, Q, K, V, mask=True, timing_what="backward", dO=dO)
                time_fwd_bwd_flash_atten = wrapper(FlashAttention2.apply, Q, K, V, mask=True, timing_what="forward_backward", dO=dO)

                K_index = torch.arange(context_length, device=device)
                Q_index = torch.arange(context_length, device=device)
                mask_matrix = Q_index[:,None]>=K_index[None,:]

                time_fwd_regular_atten = wrapper(scaled_dot_product_attention, Q, K, V, mask=mask_matrix, timing_what="forward")
                time_bwd_regular_atten = wrapper(scaled_dot_product_attention, Q, K, V, mask=mask_matrix, timing_what="backward", dO=dO)
                time_fwd_bwd_regular_atten = wrapper(scaled_dot_product_attention, Q, K, V, mask=mask_matrix, timing_what="forward_backward", dO=dO)

                del Q, K, V, dO, mask_matrix
                
                results.append({
                    "dtype": str(dtype).replace("torch.", ""),
                    "d_model": d_model,
                    "seq_len": context_length,
                    "fwd_flash_att": time_fwd_flash_atten,
                    "bwd_flash_att": time_bwd_flash_atten,
                    "full_flash_att": time_fwd_bwd_flash_atten,
                    "fwd_regular_att": time_fwd_regular_atten,
                    "bwd_regular_att": time_bwd_regular_atten,
                    "full_regular_att": time_fwd_bwd_regular_atten,
                })

    df = pd.DataFrame(results)
    print("Benchmarking Results (Latency in ms):")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def wrapper(func, Q, K, V, mask, timing_what, dO=None):
    try:
        if timing_what == "forward":
            return benchmark_forward(func, Q, K, V, mask)
        elif timing_what == "backward":
            return benchmark_backward(func, Q, K, V, dO, mask)
        elif timing_what == "forward_backward":
            return benchmark_forward_backward(func, Q, K, V, dO, mask)
        else:
            raise ValueError(
                f"Invalid timing_what: {timing_what}. "
                "Expected 'forward', 'backward', or 'forward_backward'."
            )
    except torch.cuda.OutOfMemoryError:
        return float('nan')


def benchmark_forward(func, Q, K, V, mask):
    def run_func():
        O = func(Q, K, V, mask)
    return triton.testing.do_bench(run_func, warmup=100, rep=500)
       

def benchmark_backward(func, Q, K, V, dO, mask):
    O = func(Q, K, V, mask)

    def run_func():
        O.backward(dO, retain_graph=True)
        Q.grad, K.grad, V.grad = None, None, None
    return triton.testing.do_bench(run_func, warmup=100, rep=500)


def benchmark_forward_backward(func, Q, K, V, dO, mask):
    def run_func():
        O = func(Q, K, V, mask)
        O.backward(dO, retain_graph=True)
        Q.grad, K.grad, V.grad = None, None, None
    return triton.testing.do_bench(run_func, warmup=100, rep=500)


def generate_data(
    d_model: int,
    context_length: int,
    batch_size: int = 8,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> tuple[
    Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    Float[torch.Tensor, "batch_size context_length d_model"], # pyright: ignore
    Float[torch.Tensor, "batch_size context_length d_model"]  # pyright: ignore
]:
    q = torch.randn(batch_size, context_length, d_model, requires_grad=True, device=device, dtype=dtype)
    k = torch.randn(batch_size, context_length, d_model, requires_grad=True, device=device, dtype=dtype)
    v = torch.randn(batch_size, context_length, d_model, requires_grad=True, device=device, dtype=dtype)
    grad_output = torch.randn(batch_size, context_length, d_model, device=device, dtype=dtype)
    return q, k, v, grad_output


if __name__ == "__main__":

    benchmark()


# Benchmarking Results (Latency in ms):
# Q_TILE_SIZE = 16
# K_TILE_SIZE = 16
#   dtype  d_model  seq_len  fwd_flash_att  bwd_flash_att  full_flash_att  fwd_regular_att  bwd_regular_att  full_regular_att
# float16       16      128         0.0095         0.0726          0.2775           0.0366           0.1106            0.2720
# float16       16      256         0.0118         0.0317          0.0895           0.0359           0.1076            0.2826
# float16       16      512         0.0170         0.0329          0.0831           0.0395           0.1015            0.2870
# float16       16     1024         0.0251         0.0460          0.0946           0.0486           0.1158            0.2894
# float16       16     2048         0.0479         0.0785          0.1200           0.0768           0.1658            0.2977
# float16       16     4096         0.0998         0.1765          0.2624           0.1862           0.5065            0.6287
# float16       16     8192         0.2094         0.8075          1.0111           1.4637           3.0326            4.4260
# float16       16    16384         0.6108         3.3141          3.9180           6.1253          12.2030           18.3047
# float16       16    32768         2.1262        13.1166         15.1847          24.3100          48.1506           72.3909
# float16       16    65536         8.3968        51.9812         59.9179          96.8731         192.0282          288.8001
# float16       32      128         0.0102         0.0355          0.0932           0.0355           0.1593            0.2777
# float16       32      256         0.0146         0.0397          0.0999           0.0356           0.1277            0.3222
# float16       32      512         0.0226         0.0732          0.1511           0.0437           0.1220            0.3748
# float16       32     1024         0.0358         0.0524          0.1100           0.0471           0.1175            0.2914
# float16       32     2048         0.0656         0.0700          0.1315           0.0736           0.1514            0.3022
# float16       32     4096         0.1405         0.1750          0.3068           0.1918           0.4870            0.6250
# float16       32     8192         0.2895         0.8150          1.0966           1.4635           3.0247            4.4248
# float16       32    16384         1.0204         3.3316          4.3410           6.1099          12.2087           18.3160
# float16       32    32768         3.6018        13.2281         16.8097          24.3481          48.2239           72.5124
# float16       32    65536        14.0293        52.3425         66.3391          97.0613         192.2721          289.2692
# float16       64      128         0.0109         0.0396          0.0878           0.0361           0.0971            0.2723
# float16       64      256         0.0154         0.0364          0.0952           0.0362           0.1013            0.2738
# float16       64      512         0.0198         0.0445          0.0920           0.0376           0.1085            0.2753
# float16       64     1024         0.0339         0.0513          0.1095           0.0473           0.1180            0.2839
# float16       64     2048         0.0769         0.0775          0.1507           0.0749           0.1550            0.3142
# float16       64     4096         0.1504         0.1748          0.3171           0.1902           0.4908            0.6276
# float16       64     8192         0.3165         0.8205          1.1258           1.4645           3.0223            4.4197
# float16       64    16384         1.1317         3.3587          4.4724           6.1176          12.2319           18.3494
# float16       64    32768         3.9648        13.2752         17.2131          24.3602          48.2770           72.5813
# float16       64    65536        15.4716        52.8167         68.2605          97.2724         192.6234          289.8201
# float16      128      128         0.0117         0.0391          0.0924           0.0375           0.0975            0.2706
# float16      128      256         0.0172         0.0350          0.0888           0.0373           0.0989            0.2688
# float16      128      512         0.0260         0.0439          0.1048           0.0430           0.1062            0.2826
# float16      128     1024         0.0413         0.0532          0.1129           0.0495           0.1291            0.2996
# float16      128     2048         0.0844         0.0891          0.1668           0.0793           0.1691            0.3044
# float16      128     4096         0.1654         0.1994          0.3561           0.1955           0.5003            0.6513
# float16      128     8192         0.4115         0.8751          1.2753           1.4778           3.1126            4.5423
# float16      128    16384         1.5869         3.3837          4.9457           6.1353          12.3010           18.4384
# float16      128    32768         5.5537        13.5302         18.8992          24.4633          48.4494           72.8548
# float16      128    65536        22.2358        53.2757         74.5362          97.4959         192.8466          290.2747
# float32       16      128         0.0099         0.0461          0.0999           0.0383           0.0997            0.2802
# float32       16      256         0.0105         0.0508          0.0970           0.0406           0.1116            0.2765
# float32       16      512         0.0192         0.0507          0.1120           0.0406           0.1177            0.4050
# float32       16     1024         0.0346         0.0645          0.1133           0.0580           0.1273            0.3670
# float32       16     2048         0.0656         0.1070          0.1848           0.1093           0.2450            0.4605
# float32       16     4096         0.1286         0.3677          0.4921           0.4225           1.1763            1.5635
# float32       16     8192         0.2691         1.6784          1.9408           2.9424           6.0337            8.9789
# float32       16    16384         0.9556         6.6070          7.5508          11.8369          23.5168           35.2949
# float32       16    32768         3.3994        27.0125         30.3197          47.6447          94.1076          141.6762
# float32       16    65536        13.4237       107.1722        120.0286         190.4451              NaN               NaN
# float32       32      128         0.0104         0.0453          0.0986           0.0395           0.1002            0.2733
# float32       32      256         0.0144         0.0452          0.0921           0.0406           0.1101            0.2803
# float32       32      512         0.0200         0.0538          0.0982           0.0411           0.1119            0.2818
# float32       32     1024         0.0346         0.0591          0.1083           0.0583           0.1228            0.2910
# float32       32     2048         0.0703         0.1132          0.1783           0.1119           0.2349            0.3183
# float32       32     4096         0.1399         0.3989          0.5328           0.4170           1.1991            1.5785
# float32       32     8192         0.3276         1.6892          2.0066           2.9322           6.0194            8.9768
# float32       32    16384         1.2167         6.6343          7.8316          11.7828          23.5621           35.3535
# float32       32    32768         4.2568        27.2549         31.4885          47.6515          94.2060          141.7870
# float32       32    65536        16.6483       107.4776        124.1110         190.8232              NaN               NaN
# float32       64      128         0.0112         0.0491          0.0939           0.0412           0.1010            0.2793
# float32       64      256         0.0158         0.0466          0.0991           0.0427           0.1068            0.2973
# float32       64      512         0.0241         0.0532          0.1061           0.0432           0.1152            0.2929
# float32       64     1024         0.0407         0.0703          0.1111           0.0604           0.1335            0.2994
# float32       64     2048         0.0782         0.1397          0.2114           0.1243           0.2556            0.3480
# float32       64     4096         0.1732         0.4456          0.6100           0.4338           1.2262            1.6288
# float32       64     8192         0.4301         1.7538          2.1737           2.9614           6.0624            9.0397
# float32       64    16384         1.6686         6.9079          8.5678          12.0365          23.8826           35.9262
# float32       64    32768         5.7838        27.4739         33.1828          47.8600          94.4639          142.2643
# float32       64    65536        23.1111       109.2546        131.8588         191.4169              NaN               NaN
# float32      128      128         0.0132         0.0507          0.0945           0.0436           0.1094            0.2877
# float32      128      256         0.0188         0.0523          0.1030           0.0451           0.1055            0.2859
# float32      128      512         0.0312         0.0591          0.1053           0.0487           0.1134            0.2870
# float32      128     1024         0.0556         0.0884          0.1384           0.0695           0.1386            0.2952
# float32      128     2048         0.1041         0.1843          0.2807           0.1447           0.2881            0.4056
# float32      128     4096         0.2490         0.5992          0.8384           0.4925           1.3310            1.8045
# float32      128     8192         0.9644         2.2850          3.2391           3.1746           6.3576            9.6064
# float32      128    16384         2.8473         8.2268         11.0606          12.5748          24.6390           37.2383
# float32      128    32768        10.9503        32.7853         43.8113          50.0547          97.7794          147.8055
# float32      128    65536        42.3273       130.5045        173.1065         199.8475              NaN               NaN