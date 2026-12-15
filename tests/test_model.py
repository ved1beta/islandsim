import pytest
import torch

from islandsim.config.schema import ModelConfig
from islandsim.model.llama import build_model

VOCAB = 32000


@pytest.mark.parametrize("size,target", [("tiny", 20e6), ("150M", 150e6), ("400M", 400e6), ("1B", 1.0e9)])
def test_preset_param_counts(size, target):
    with torch.device("meta"):
        m = build_model(ModelConfig(size=size), VOCAB, seed=0)
    n = sum(p.numel() for p in m.parameters())
    assert abs(n - target) / target < 0.20, f"{size}: {n/1e6:.1f}M"


def test_init_is_deterministic():
    cfg = ModelConfig(size="custom", d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=32)
    a, b = build_model(cfg, 100, seed=7), build_model(cfg, 100, seed=7)
    c = build_model(cfg, 100, seed=8)
    for pa, pb, pc in zip(a.parameters(), b.parameters(), c.parameters()):
        assert torch.equal(pa, pb)
    assert any(not torch.equal(pa, pc) for pa, pc in zip(a.parameters(), c.parameters()) if pa.dim() > 1)


def test_build_model_does_not_disturb_global_rng():
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    build_model(ModelConfig(size="custom", d_model=32, n_layers=1, n_heads=2, ffn_dim=64), 50, seed=3)
    assert torch.equal(torch.rand(3), expected)


def test_causal():
    """Changing a future token must not change logits at earlier positions."""
    cfg = ModelConfig(size="custom", d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=32)
    m = build_model(cfg, 100, seed=0).eval()
    x = torch.randint(0, 100, (2, 16))
    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 1) % 100
    with torch.no_grad():
        assert torch.allclose(m(x)[:, :10], m(x2)[:, :10], atol=1e-6)
        assert not torch.allclose(m(x)[:, 10:], m(x2)[:, 10:])


def test_initial_loss_near_uniform():
    cfg = ModelConfig(size="custom", d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=32)
    m = build_model(cfg, 100, seed=0)
    x = torch.randint(0, 100, (4, 32))
    _, loss = m(x, x)
    assert abs(loss.item() - torch.log(torch.tensor(100.0)).item()) < 0.3
