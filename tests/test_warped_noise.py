"""warped noise가 분포를 지키면서 움직임을 따라가는지, 학습 함수에 정확히 한 번 들어가는지 확인한다."""

from math import erf, sqrt

import numpy as np
import pytest
import torch

from robot_world_model.warped_noise import degrade, replace_first_randn, warp_sequence, warp_step

HEIGHT, WIDTH, CHANNELS = 64, 80, 16


@pytest.fixture
def initial():
    return np.random.default_rng(20260818).standard_normal((CHANNELS, HEIGHT, WIDTH))


def translation(frames, dy, dx):
    forward = np.zeros((frames - 1, HEIGHT, WIDTH, 2), dtype=np.int64)
    forward[..., 0], forward[..., 1] = dy, dx
    return forward, -forward


def morans_i(field):
    """이웃한 칸끼리의 상관. 독립 노이즈면 0에 가깝다."""

    values = field - field.mean()
    pairs = (values[:-1] * values[1:]).sum() + (values[:, :-1] * values[:, 1:]).sum()
    neighbours = (field.shape[0] - 1) * field.shape[1] + field.shape[0] * (field.shape[1] - 1)
    return field.size / neighbours * pairs / (values * values).sum()


def ks_distance(sample):
    ordered = np.sort(sample.ravel())
    cdf = np.array([0.5 * (1.0 + erf(value / sqrt(2.0))) for value in ordered])
    ranks = np.arange(ordered.size + 1) / ordered.size
    return max(np.abs(cdf - ranks[:-1]).max(), np.abs(ranks[1:] - cdf).max())


def test_translation_keeps_mean_and_variance(initial):
    for frame in warp_sequence(initial, *translation(5, 2, 3), seed=1):
        assert abs(frame.mean()) < 0.05
        assert abs(frame.std() - 1.0) < 0.12


def test_warped_noise_stays_normal(initial):
    assert ks_distance(warp_sequence(initial, *translation(5, 1, 2), seed=2)[-1]) < 0.05


def test_warped_noise_has_no_spatial_correlation(initial):
    for frame in warp_sequence(initial, *translation(5, 2, 2), seed=3):
        assert abs(morans_i(frame[0])) < 0.05


def test_bilinear_warp_would_fail_the_same_check(initial):
    field = torch.from_numpy(initial[:1]).unsqueeze(0).float()
    theta = torch.tensor([[[1.0, 0.0, 0.03], [0.0, 1.0, 0.05]]])
    grid = torch.nn.functional.affine_grid(theta, field.shape, align_corners=False)
    for _ in range(4):
        field = torch.nn.functional.grid_sample(
            field, grid, mode="bilinear", align_corners=False, padding_mode="reflection"
        )
    assert abs(morans_i(field[0, 0].numpy())) > 0.15


@pytest.mark.parametrize("sign", [3, -4])
def test_diverging_and_converging_flow_keep_variance(initial, sign):
    ys, xs = np.meshgrid(np.arange(HEIGHT), np.arange(WIDTH), indexing="ij")
    forward = np.stack([np.sign(ys - HEIGHT // 2), np.sign(xs - WIDTH // 2)], axis=-1)[None] * sign
    out = warp_sequence(initial, forward, -forward, seed=4)
    assert np.isfinite(out).all()
    assert abs(out[-1].std() - 1.0) < 0.2


def test_noise_follows_the_flow(initial):
    out = warp_sequence(initial, *translation(3, 4, 0), seed=6)
    first, second = out[0, 0], out[1, 0]
    assert np.corrcoef(first[:-4].ravel(), second[4:].ravel())[0, 1] > 0.5
    assert abs(np.corrcoef(first.ravel(), second.ravel())[0, 1]) < 0.2


def test_zero_flow_keeps_the_noise(initial):
    out = warp_sequence(initial, *translation(3, 0, 0), seed=7)
    assert np.corrcoef(out[0].ravel(), out[-1].ravel())[0, 1] > 0.95


def test_warp_step_rejects_wrong_shapes():
    noise, flow = np.zeros((2, 8, 8)), np.zeros((8, 8, 2), dtype=np.int64)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        warp_step(noise, np.zeros((4, 4)), flow, flow, rng)
    with pytest.raises(ValueError):
        warp_step(noise, np.ones((8, 8)), np.zeros((8, 8, 3), dtype=np.int64), flow, rng)


def test_degrade_without_mixing_returns_the_warped_noise():
    noise = torch.randn(3, 16, 5, 8, 10)
    assert torch.equal(degrade(noise, 0.0, 0.0), noise)


@pytest.mark.parametrize("gamma", [0.2, 0.5, 0.7, 1.0])
def test_degrade_keeps_unit_variance(gamma):
    out = degrade(torch.randn(8, 16, 5, 32, 40), gamma, gamma)
    assert abs(out.std() - 1.0) < 0.02


def test_full_mixing_removes_the_correlation():
    noise = torch.randn(8, 16, 5, 32, 40)
    pair = torch.stack([noise.flatten(), degrade(noise, 1.0, 1.0).flatten()])
    assert abs(torch.corrcoef(pair)[0, 1]) < 0.1


def test_degrade_rejects_invalid_range():
    with pytest.raises(ValueError):
        degrade(torch.randn(1, 4), 0.8, 0.2)
    with pytest.raises(ValueError):
        degrade(torch.randn(1, 4), 0.0, 1.5)


def test_replacement_is_used_exactly_once():
    replacement = torch.full((2, 16, 5, 32, 40), 7.0)
    with replace_first_randn(replacement) as state:
        first = torch.randn((2, 16, 5, 32, 40))
        second = torch.randn((2, 16, 5, 32, 40))
    assert state["used"]
    assert torch.equal(first, replacement)
    assert not torch.equal(second, replacement)


def test_replacement_ignores_other_shapes():
    with replace_first_randn(torch.full((4, 3), 5.0)) as state:
        assert torch.randn((8, 8)).shape == (8, 8)
    assert not state["used"]


def test_replacement_accepts_size_keyword_and_dtype():
    with replace_first_randn(torch.full((4, 3), 5.0)):
        out = torch.randn(size=(4, 3), dtype=torch.float64)
    assert out.dtype == torch.float64
    assert out.eq(5.0).all()


def test_randn_is_restored_even_after_an_error():
    original = torch.randn
    with pytest.raises(RuntimeError), replace_first_randn(torch.zeros(2, 2)):
        raise RuntimeError
    assert torch.randn is original
