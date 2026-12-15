import pytest
import torch

from islandsim.compress import CastCompressor, IntKCompressor


@pytest.mark.parametrize("comp", [CastCompressor("identity"), CastCompressor("fp16"), CastCompressor("bf16"),
                                  IntKCompressor(8), IntKCompressor(4), IntKCompressor(2), IntKCompressor(1),
                                  IntKCompressor(4, stochastic=False)])
@pytest.mark.parametrize("numel", [1, 255, 1000, 4096])
def test_payload_size_is_exact_and_data_independent(comp, numel):
    for scale in (1e-6, 1.0, 1e3):
        p, nb = comp.encode(torch.randn(numel) * scale, {}, torch.Generator().manual_seed(0))
        assert p.dtype == torch.uint8 and nb == p.numel() == comp.nbytes(numel)
        assert comp.decode(p, numel).shape == (numel,)


def test_identity_is_lossless():
    x = torch.randn(1000)
    c = CastCompressor("identity")
    assert torch.equal(c.decode(c.encode(x, {})[0], 1000), x)


@pytest.mark.parametrize("bits", [8, 4, 2])
def test_intk_nearest_error_bound(bits):
    c = IntKCompressor(bits, block_size=64, stochastic=False, error_feedback=False)
    x = torch.randn(64 * 10)
    y = c.decode(c.encode(x, {})[0], x.numel())
    step = x.view(10, 64).abs().amax(1, keepdim=True) / c.qmax
    assert ((x - y).view(10, 64).abs() <= step / 2 + 1e-6).all()


@pytest.mark.parametrize("bits", [2, 4])
def test_intk_stochastic_rounding_is_unbiased(bits):
    c = IntKCompressor(bits, block_size=128, stochastic=True, error_feedback=False)
    x = torch.randn(128)
    g = torch.Generator().manual_seed(0)
    mean = torch.stack([c.decode(c.encode(x, {}, g)[0], 128) for _ in range(4000)]).mean(0)
    assert (mean - x).abs().max() < 0.08 * x.abs().max()


def test_zero_tensor():
    c = IntKCompressor(4)
    assert torch.equal(c.decode(c.encode(torch.zeros(300), {})[0], 300), torch.zeros(300))


@pytest.mark.parametrize("comp", [IntKCompressor(1), IntKCompressor(2, stochastic=False), IntKCompressor(4),
                                  IntKCompressor(8), CastCompressor("bf16", error_feedback=True)])
def test_error_feedback_is_lossless_over_time(comp):
    """Required test 4: sum of decoded payloads + final residual == sum of inputs."""
    g = torch.Generator().manual_seed(0)
    state: dict = {}
    xs = [torch.randn(1000, dtype=torch.float64).float() for _ in range(25)]
    decoded = [comp.decode(comp.encode(x, state, g)[0], 1000) for x in xs]
    lhs = torch.stack(decoded).double().sum(0) + state["residual"].double()
    assert torch.allclose(lhs, torch.stack(xs).double().sum(0), atol=1e-4)


@pytest.mark.parametrize("comp", [IntKCompressor(1), IntKCompressor(2, stochastic=False), IntKCompressor(4)])
def test_error_feedback_residual_stays_bounded(comp):
    g = torch.Generator().manual_seed(0)
    state: dict = {}
    for _ in range(200):
        comp.encode(torch.randn(4096), state, g)
    assert state["residual"].pow(2).mean().sqrt() < 2.0


def test_scaled_sign_matches_mean_abs():
    c = IntKCompressor(1, block_size=8, error_feedback=False)
    x = torch.tensor([1.0, -3.0, 2.0, -2.0, 1.0, -3.0, 2.0, -2.0])
    assert torch.allclose(c.decode(c.encode(x, {})[0], 8), torch.tensor([2.0, -2.0, 2.0, -2.0] * 2))
