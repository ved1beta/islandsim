import pytest

from islandsim.config.schema import DataConfig, ModelConfig, Scenario, TrainConfig


@pytest.fixture
def tiny_scenario():
    """A ~1 s CPU scenario: very small model, small synthetic chain."""

    def make(**train_overrides):
        train = dict(seed=0, total_tokens=20 * 8 * 64, seq_len=64, global_batch_seqs=8, micro_batch_seqs=4,
                     lr=3e-3, warmup_steps=5, eval_interval=10, eval_seqs=32, log_interval=5, device="cpu")
        train.update(train_overrides)
        return Scenario(
            name="test_tiny",
            model=ModelConfig(size="custom", d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=64),
            data=DataConfig(kind="synthetic", vocab_size=128, synthetic_tokens=200_000, synthetic_branching=4),
            train=TrainConfig(**train),
        )

    return make
