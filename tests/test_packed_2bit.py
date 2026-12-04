import pytest
import torch
import torch.nn.functional as F
from torch import nn

from src.gate_up_quantization import quantize_gate_up_projections
from src.packed_2bit import Packed2BitLinear, pack_2bit, q2_matmul, unpack_2bit

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

N, K = 9728, 2560  # Qwen3-4B gate/up


@pytest.fixture(scope="module")
def weight():
    torch.manual_seed(0)
    return (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)


def test_unpack_matches_fake_quant(weight):
    """Packing + unpacking reproduces gate_up_quantization.py up to BF16 storage of scale/min."""
    holder = nn.Module()
    holder.gate_proj = nn.Linear(K, N, bias=False, device="cuda", dtype=torch.bfloat16)
    holder.gate_proj.weight.data.copy_(weight)
    reference = quantize_gate_up_projections(holder, bits=2, group_size=32).gate_proj.weight.float()

    dequant = unpack_2bit(*pack_2bit(weight)).float()
    rel = (dequant - reference).norm() / reference.norm()
    assert rel < 1e-2, rel


@pytest.mark.parametrize("m", [1, 3, 16, 100, 512, 2048])
def test_kernel_matches_reference(weight, m):
    packed = pack_2bit(weight)
    dequant = unpack_2bit(*packed)
    x = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
    expected = F.linear(x.float(), dequant.float())
    out = q2_matmul(x, *packed).float()
    rel = (out - expected).norm() / expected.norm()
    assert rel < 1e-2, rel


def test_layer_with_lora(weight):
    linear = nn.Linear(K, N, bias=False, device="cuda", dtype=torch.bfloat16)
    linear.weight.data.copy_(weight)
    layer = Packed2BitLinear.from_linear(linear)
    layer.add_random_lora(rank=64, alpha=64)
    x = torch.randn(2, 7, K, device="cuda", dtype=torch.bfloat16)

    dequant = unpack_2bit(layer.qweight, layer.scales, layer.mins).float()
    lora = layer.lora_b.float() @ layer.lora_a.float()
    expected = F.linear(x.float(), dequant + layer.lora_scale * lora)
    out = layer(x).float()
    assert out.shape == (2, 7, N)
    assert (out - expected).norm() / expected.norm() < 1e-2
