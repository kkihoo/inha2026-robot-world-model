"""후처리가 배경은 입력으로 되돌리고 움직인 부분은 남기는지 확인한다."""

import pytest
import torch

from robot_world_model.postprocess import static_anchor, to_delivery


def test_static_video_is_unchanged():
    observed = torch.linspace(-1.0, 1.0, 3 * 32 * 48).reshape(1, 3, 1, 32, 48)
    video = observed.repeat(1, 1, 16, 1, 1)
    assert torch.equal(static_anchor(video, observed), video)


def test_background_is_anchored_and_motion_is_kept():
    observed = torch.zeros(1, 3, 1, 64, 64)
    video = torch.full((1, 3, 16, 64, 64), 0.04)
    video[:, :, 1:, 24:40, 24:40] = 0.9
    output = static_anchor(video, observed)
    assert torch.equal(output[:, :, :1], observed)
    assert output[:, :, 8, 32, 32].mean() > 0.5
    assert output[:, :, 8, 2, 2].abs().max() == 0


def test_moved_area_stays_generated_until_the_end():
    observed = torch.zeros(1, 3, 1, 64, 64)
    video = torch.zeros(1, 3, 16, 64, 64)
    video[:, :, 4, 24:40, 24:40] = 0.9
    video[:, :, 5:, 24:40, 24:40] = 0.05
    assert static_anchor(video, observed)[0, 0, 15, 32, 32] == pytest.approx(0.05)


def test_wrong_shapes_are_rejected():
    observed = torch.zeros(1, 3, 1, 32, 32)
    with pytest.raises(ValueError):
        static_anchor(torch.zeros(1, 2, 16, 32, 32), observed)
    with pytest.raises(ValueError):
        static_anchor(torch.zeros(1, 3, 16, 32, 16), observed)


def test_delivery_size_padding_and_first_frame():
    first = torch.rand(3, 1, 320, 512) * 2 - 1
    output = to_delivery(torch.zeros(1, 3, 16, 256, 320), first)
    assert output.shape == (1, 3, 16, 320, 512)
    assert torch.equal(output[0, :, :1], first)
    assert output[0, :, 1:, :, :42].eq(-1).all() and output[0, :, 1:, :, 469:].eq(-1).all()
    assert output[0, :, 1:, :, 42:469].eq(0).all()
