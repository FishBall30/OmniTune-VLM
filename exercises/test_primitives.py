import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from exercises.day1_primitives import (
    CLIPLoss, SigLIPLoss, GroupedQueryAttention, LoRALinear, PatchEmbed,
    interpolate_position_embeddings, rope, stable_cross_entropy, stable_softmax, train_accumulated,
)


def test_softmax_and_ce_extreme_values():
    x = torch.tensor([[10000.0, 10001.0, -10000.0], [-9999.0, -10000.0, -10001.0]], requires_grad=True)
    labels = torch.tensor([1, 2])
    torch.testing.assert_close(stable_softmax(x), x.softmax(-1))
    torch.testing.assert_close(stable_cross_entropy(x, labels), F.cross_entropy(x, labels))
    stable_cross_entropy(x, labels).backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_causal_and_cached_multi_token_equivalence(kv_heads):
    torch.manual_seed(9)
    layer = GroupedQueryAttention(32, 4, kv_heads).eval()
    x = torch.randn(2, 7, 32)
    full, full_cache = layer(x)
    prefix, cache = layer(x[:, :3])
    suffix, cache = layer(x[:, 3:], cache)
    torch.testing.assert_close(torch.cat([prefix, suffix], 1), full)
    torch.testing.assert_close(cache[0], full_cache[0])
    changed = x.clone()
    changed[:, 4:] += 50
    torch.testing.assert_close(layer(changed)[0][:, :4], full[:, :4])
    assert cache[0].shape == (2, kv_heads, 7, 8)


def test_rope_relative_inner_product():
    torch.manual_seed(1)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    lhs = (rope(q, torch.tensor([3])) * rope(k, torch.tensor([8]))).sum()
    rhs = (q * rope(k, torch.tensor([5]))).sum()
    torch.testing.assert_close(lhs, rhs)


def test_contrastive_losses_have_known_targets_and_gradients():
    identity = torch.eye(8, requires_grad=True)
    assert CLIPLoss()(identity, identity) < 1e-4
    identical = torch.ones(8, 8)
    torch.testing.assert_close(CLIPLoss()(identical, identical), torch.tensor(math.log(8)))
    loss_fn = SigLIPLoss()
    loss = loss_fn(identity, identity)
    loss.backward()
    assert torch.isfinite(identity.grad).all()
    assert loss_fn.bias.grad is not None
    labels = 2 * torch.eye(8) - 1
    expected = F.softplus(-labels * (10 * torch.eye(8) - 10)).sum() / 8
    torch.testing.assert_close(loss, expected)


def test_patch_and_position_interpolation():
    assert PatchEmbed()(torch.randn(2, 3, 224, 224)).shape == (2, 256, 64)
    p = torch.randn(1, 257, 32)
    bigger = interpolate_position_embeddings(p, (16, 16), (24, 24))
    assert bigger.shape == (1, 577, 32)
    torch.testing.assert_close(bigger[:, 0], p[:, 0])
    with pytest.raises(ValueError):
        PatchEmbed()(torch.randn(1, 3, 225, 224))


def test_lora_zero_initialization_and_first_gradient():
    layer = LoRALinear(nn.Linear(8, 4))
    x = torch.randn(3, 8)
    torch.testing.assert_close(layer(x), layer.base(x))
    layer(x).sum().backward()
    assert layer.base.weight.grad is None
    assert torch.count_nonzero(layer.a.grad) == 0
    assert torch.count_nonzero(layer.b.grad) > 0


def test_accumulation_matches_full_batch_including_short_batch():
    torch.manual_seed(13)
    x, y = torch.randn(11, 4), torch.randint(0, 2, (11,))
    a, b = nn.Linear(4, 2), nn.Linear(4, 2)
    b.load_state_dict(a.state_dict())
    train_accumulated(a, [(x, y)], warmup_steps=0)
    train_accumulated(b, list(zip(x.split(4), y.split(4))), accumulation=3, warmup_steps=0)
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa, pb)
    history = train_accumulated(a, list(zip(x.split(4), y.split(4))), accumulation=2)
    assert [row["samples"] for row in history] == [8, 3]
