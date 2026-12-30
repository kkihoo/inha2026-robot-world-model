"""adapter가 처음에는 아무 영향이 없고, 학습되면 action에 따라 달라지는지 확인한다."""

import pytest
import torch

from robot_world_model.action_adapter import ActionAdapter, ActionTokenizer, AdapterConfig

SMALL = AdapterConfig(model_channels=64, token_channels=32, inner_channels=32, heads=4)


@pytest.fixture
def adapter():
    torch.manual_seed(0)
    return ActionAdapter(2, SMALL)


@pytest.fixture
def trained(adapter):
    with torch.no_grad():
        for attention in adapter.attentions:
            attention.to_out.weight.normal_(std=0.05)
    return adapter


def test_new_adapter_leaves_the_block_output_unchanged(adapter):
    hidden = torch.randn(2, 5, 4, 5, 64)
    tokens = adapter.tokenizer(torch.randn(2, 16, 6))
    assert torch.equal(adapter.add_to(0, hidden, tokens), hidden)


def test_gradient_reaches_the_zero_output_projection(adapter):
    tokens = adapter.tokenizer(torch.randn(2, 16, 6))
    adapter.attentions[0](torch.randn(2, 100, 64), tokens).sum().backward()
    assert adapter.attentions[0].to_out.weight.grad.abs().max() > 0


def test_different_actions_change_the_output(trained):
    hidden = torch.randn(1, 5, 4, 5, 64)
    first, second = (trained.tokenizer(torch.randn(1, 16, 6)) for _ in range(2))
    assert (trained.add_to(0, hidden, first) - trained.add_to(0, hidden, second)).abs().mean() > 1e-5


def test_each_screen_position_gets_its_own_change(trained):
    x = torch.randn(1, 300, 64)
    change = trained.attentions[0](x, trained.tokenizer(torch.randn(1, 16, 6)))[0].abs().mean(dim=-1)
    assert change.std() / change.mean() > 0.01


def test_tokenizer_distinguishes_order_and_time(adapter):
    action = torch.randn(1, 16, 6)
    assert (adapter.tokenizer(action) - adapter.tokenizer(action.flip(1))).abs().mean() > 1e-4
    early, late = torch.zeros(1, 16, 6), torch.zeros(1, 16, 6)
    early[0, 3] = late[0, 12] = 1.0
    assert (adapter.tokenizer(early) - adapter.tokenizer(late)).abs().mean() > 1e-3


def test_output_scale_is_linear_and_zero_turns_it_off(trained):
    hidden = torch.randn(1, 5, 4, 5, 64)
    tokens = trained.tokenizer(torch.randn(1, 16, 6))
    full = trained.add_to(0, hidden, tokens) - hidden
    trained.output_scale = 0.5
    assert torch.allclose(trained.add_to(0, hidden, tokens) - hidden, full / 2, atol=1e-6)
    trained.output_scale = 0.0
    assert torch.equal(trained.add_to(0, hidden, tokens), hidden)


def test_tokenizer_follows_the_module_dtype(adapter):
    action = torch.randn(1, 16, 6)
    assert adapter.tokenizer(action).dtype == torch.float32
    adapter.to(torch.bfloat16)
    assert adapter.tokenizer(action).dtype == torch.bfloat16


def test_full_size_parameter_count():
    count = sum(p.numel() for p in ActionAdapter(28, AdapterConfig()).parameters())
    assert count == 33_287_424


def test_invalid_shapes_are_rejected():
    with pytest.raises(ValueError):
        ActionTokenizer(SMALL)(torch.randn(2, 8, 6))
    with pytest.raises(ValueError):
        AdapterConfig(inner_channels=250, heads=4)
