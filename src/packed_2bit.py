"""Real packed 2-bit gate/up layers for inference benchmarks.

Same quantization as ``src/gate_up_quantization.py`` (asymmetric 2-bit codes,
one scale and one min per group of ``group_size`` input weights), but the
codes are stored packed (16 per int32) and a Triton kernel dequantizes them on
the fly inside the matmul, so no BF16 copy of the weight is ever materialized.

Layout for a weight of shape [N, K] (out_features, in_features):
    qweight  int32 [K // 16, N]          qweight[i, n] bits 2j..2j+1 = code[n, 16 i + j]
    scales   bf16  [K // group_size, N]
    mins     bf16  [K // group_size, N]
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

CODES_PER_INT = 16


def pack_2bit(weight: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``weight`` [N, K] exactly as gate_up_quantization.py does and pack it."""
    n, k = weight.shape
    if k % group_size or group_size % CODES_PER_INT:
        raise ValueError(f"K={k} must be divisible by group_size={group_size}, itself a multiple of 16")
    source = weight.detach().float().view(n, k // group_size, group_size)
    minimum = source.amin(dim=2, keepdim=True)
    scale = (source.amax(dim=2, keepdim=True) - minimum) / 3
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = torch.round((source - minimum) / scale).clamp_(0, 3).to(torch.int64).view(n, k)

    # Pack 16 consecutive K codes into one int32, K-major so the kernel reads [K/16, N].
    codes = codes.t().contiguous().view(k // CODES_PER_INT, CODES_PER_INT, n)
    shifts = (2 * torch.arange(CODES_PER_INT, device=weight.device, dtype=torch.int64)).view(1, -1, 1)
    packed = (codes << shifts).sum(dim=1)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)

    scales = scale.squeeze(2).t().contiguous().to(torch.bfloat16)
    mins = minimum.squeeze(2).t().contiguous().to(torch.bfloat16)
    return packed.contiguous(), scales, mins


def unpack_2bit(packed: torch.Tensor, scales: torch.Tensor, mins: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Reference dequantization (PyTorch) back to a BF16 [N, K] weight."""
    k = packed.shape[0] * CODES_PER_INT
    shifts = (2 * torch.arange(CODES_PER_INT, device=packed.device, dtype=torch.int32)).view(1, -1, 1)
    codes = ((packed.unsqueeze(1) >> shifts) & 3).view(k, -1).float()
    scale = scales.float().repeat_interleave(group_size, dim=0)
    minimum = mins.float().repeat_interleave(group_size, dim=0)
    return (codes * scale + minimum).to(torch.bfloat16).t().contiguous()


def _configs() -> list[triton.Config]:
    configs = []
    # Small M (decode): one row block, wide N/K tiles.
    for bn in (32, 64, 128):
        for bk in (64, 128, 256):
            for stages in (2, 3, 4):
                configs.append(triton.Config({"BLOCK_M": 16, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=4, num_stages=stages))
    # Large M (prefill).
    for bm, bn, bk, warps in (
        (64, 64, 64, 4), (64, 128, 64, 4), (128, 64, 64, 4), (128, 128, 64, 8),
        (128, 128, 32, 4), (64, 256, 64, 8), (128, 256, 64, 8), (32, 64, 128, 4), (32, 128, 64, 4),
    ):
        for stages in (3, 4):
            configs.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps, num_stages=stages))
    return configs


def _prune(configs, named_args, **kwargs):
    m_bucket = named_args["M_BUCKET"]
    k = named_args["K"]
    keep = []
    for config in configs:
        bm, bk = config.kwargs["BLOCK_M"], config.kwargs["BLOCK_K"]
        if k % bk:
            continue
        if m_bucket <= 16 and bm != 16:
            continue
        if m_bucket > 16 and bm == 16 and m_bucket > 64:
            continue
        keep.append(config)
    return keep


@triton.autotune(configs=_configs(), key=["M_BUCKET", "N", "K"], prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _q2_matmul_kernel(
    a_ptr, q_ptr, s_ptr, z_ptr, c_ptr,
    M, N, K, M_BUCKET,
    stride_am, stride_ak, stride_cm, stride_cn,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kp = tl.arange(0, BLOCK_K // 16)
    offs_kg = tl.arange(0, BLOCK_K // GROUP_SIZE)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    q_ptrs = q_ptr + offs_kp[:, None] * N + offs_n[None, :]
    s_ptrs = s_ptr + offs_kg[:, None] * N + offs_n[None, :]
    z_ptrs = z_ptr + offs_kg[:, None] * N + offs_n[None, :]
    shifts = (tl.arange(0, 16) * 2)[None, :, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        q = tl.load(q_ptrs, mask=mask_n[None, :], other=0)
        s = tl.load(s_ptrs, mask=mask_n[None, :], other=0.0).to(tl.float32)
        z = tl.load(z_ptrs, mask=mask_n[None, :], other=0.0).to(tl.float32)

        codes = (q[:, None, :] >> shifts) & 3                       # [BK/16, 16, BN]
        codes = tl.reshape(codes, (BLOCK_K // GROUP_SIZE, GROUP_SIZE, BLOCK_N)).to(tl.float32)
        w = codes * s[:, None, :] + z[:, None, :]                   # [BK/G, G, BN]
        w = tl.reshape(w, (BLOCK_K, BLOCK_N)).to(tl.bfloat16)

        acc = tl.dot(a, w, acc)
        a_ptrs += BLOCK_K * stride_ak
        q_ptrs += (BLOCK_K // 16) * N
        s_ptrs += (BLOCK_K // GROUP_SIZE) * N
        z_ptrs += (BLOCK_K // GROUP_SIZE) * N

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
        for bn in (32, 64, 128) for bk in (128, 256, 512) for w in (2, 4, 8) for s in (2, 3)
    ],
    key=["N", "K"],
)
@triton.jit
def _q2_gemv_kernel(
    a_ptr, q_ptr, s_ptr, z_ptr, c_ptr,
    N, K,
    stride_am, stride_cm,
    GROUP_SIZE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """One activation row per program along axis 1. Uses
    sum_k a_k (c_k s_g + z_g) = s_g * sum_k a_k c_k + z_g * sum_k a_k per group."""
    pid_n = tl.program_id(0)
    row = tl.program_id(1)
    NG: tl.constexpr = BLOCK_K // GROUP_SIZE

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    offs_kp = tl.arange(0, BLOCK_K // 16)
    offs_kg = tl.arange(0, NG)
    shifts = (tl.arange(0, 16) * 2)[None, :, None]

    a_ptrs = a_ptr + row * stride_am + offs_k
    q_ptrs = q_ptr + offs_kp[:, None] * N + offs_n[None, :]
    s_ptrs = s_ptr + offs_kg[:, None] * N + offs_n[None, :]
    z_ptrs = z_ptr + offs_kg[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for _ in range(0, K // BLOCK_K):
        a = tl.load(a_ptrs).to(tl.float32)
        q = tl.load(q_ptrs, mask=mask_n[None, :], other=0)
        s = tl.load(s_ptrs, mask=mask_n[None, :], other=0.0).to(tl.float32)
        z = tl.load(z_ptrs, mask=mask_n[None, :], other=0.0).to(tl.float32)

        codes = ((q[:, None, :] >> shifts) & 3).to(tl.float32)               # [BK/16, 16, BN]
        codes = tl.reshape(codes, (NG, GROUP_SIZE, BLOCK_N))
        a3 = tl.reshape(a, (NG, GROUP_SIZE))
        dot_c = tl.sum(codes * a3[:, :, None], axis=1)                      # [NG, BN]
        a_sum = tl.sum(a3, axis=1)                                           # [NG]
        acc += tl.sum(dot_c * s + a_sum[:, None] * z, axis=0)

        a_ptrs += BLOCK_K
        q_ptrs += (BLOCK_K // 16) * N
        s_ptrs += NG * N
        z_ptrs += NG * N

    tl.store(c_ptr + row * stride_cm + offs_n, acc.to(tl.bfloat16), mask=mask_n)


GEMV_MAX_M = 4


def q2_matmul(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, mins: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """``x`` [M, K] bf16 @ dequant(W).T -> [M, N] bf16."""
    m, k = x.shape
    n = qweight.shape[1]
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    if m <= GEMV_MAX_M:
        if x.stride(1) != 1:
            x = x.contiguous()
        _q2_gemv_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK_N"]), m)](
            x, qweight, scales, mins, out, n, k, x.stride(0), out.stride(0), GROUP_SIZE=group_size,
        )
        return out
    m_bucket = 1 << max(0, math.ceil(math.log2(max(m, 1))))
    m_bucket = min(m_bucket, 4096)

    def grid(meta):
        return (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)

    _q2_matmul_kernel[grid](
        x, qweight, scales, mins, out,
        m, n, k, m_bucket,
        x.stride(0), x.stride(1), out.stride(0), out.stride(1),
        GROUP_SIZE=group_size,
    )
    return out


class Packed2BitLinear(nn.Module):
    """Bias-free linear layer with packed 2-bit weights and an optional unmerged LoRA path."""

    def __init__(self, in_features: int, out_features: int, group_size: int = 32, device=None) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("qweight", torch.empty(in_features // CODES_PER_INT, out_features, dtype=torch.int32, device=device))
        self.register_buffer("scales", torch.empty(in_features // group_size, out_features, dtype=torch.bfloat16, device=device))
        self.register_buffer("mins", torch.empty(in_features // group_size, out_features, dtype=torch.bfloat16, device=device))
        self.lora_a: nn.Parameter | None = None
        self.lora_b: nn.Parameter | None = None
        self.lora_scale = 1.0

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 32) -> "Packed2BitLinear":
        if linear.bias is not None:
            raise ValueError("Packed2BitLinear does not support bias")
        layer = cls(linear.in_features, linear.out_features, group_size, device=linear.weight.device)
        layer.qweight, layer.scales, layer.mins = pack_2bit(linear.weight, group_size)
        return layer

    def add_random_lora(self, rank: int, alpha: int) -> None:
        """LoRA with the same shapes and init scale as src/adapters.py, but random B so the path does real work."""
        device = self.qweight.device
        self.lora_a = nn.Parameter(torch.empty(rank, self.in_features, device=device, dtype=torch.bfloat16), requires_grad=False)
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_b = nn.Parameter(torch.randn(self.out_features, rank, device=device, dtype=torch.bfloat16) * 1e-4, requires_grad=False)
        self.lora_scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        if x2d.stride(1) != 1:
            x2d = x2d.contiguous()
        out = q2_matmul(x2d, self.qweight, self.scales, self.mins, self.group_size)
        if self.lora_a is not None:
            out = out + self.lora_scale * F.linear(F.linear(x2d, self.lora_a), self.lora_b)
        return out.view(*shape[:-1], self.out_features)


def load_lora(model: nn.Module, state: dict[str, torch.Tensor], rank: int, alpha: int) -> int:
    """Attach trained adapters (``adapter_model.pt`` from src/adapters.py) to the packed layers."""
    loaded = 0
    for name, module in model.named_modules():
        if not isinstance(module, Packed2BitLinear):
            continue
        a, b = state[f"{name}.lora_a"], state[f"{name}.lora_b"]
        device = module.qweight.device
        module.lora_a = nn.Parameter(a.to(device=device, dtype=torch.bfloat16), requires_grad=False)
        module.lora_b = nn.Parameter(b.to(device=device, dtype=torch.bfloat16), requires_grad=False)
        module.lora_scale = alpha / rank
        loaded += 1
    if loaded * 2 != len(state):
        raise ValueError(f"Loaded {loaded} layers but the adapter has {len(state)} tensors")
    return loaded


def pack_gate_up(model: nn.Module, group_size: int = 32, lora_rank: int | None = None, lora_alpha: int = 64) -> int:
    """Replace every ``gate_proj``/``up_proj`` Linear with Packed2BitLinear (in place, one at a time)."""
    replaced = 0
    for parent in list(model.modules()):
        for name in ("gate_proj", "up_proj"):
            child = getattr(parent, name, None)
            if not isinstance(child, nn.Linear):
                continue
            packed = Packed2BitLinear.from_linear(child, group_size)
            if lora_rank:
                packed.add_random_lora(lora_rank, lora_alpha)
            setattr(parent, name, packed)
            del child
            replaced += 1
    if replaced == 0:
        raise ValueError("No gate_proj/up_proj Linear layers found")
    torch.cuda.empty_cache()
    return replaced
