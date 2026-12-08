"""Test S4, mỗi giá trị kỳ vọng được tính tay trong comment.

Chạy: python -m pytest submission/stretch -q
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dr_grpo import dr_grpo_advantages, dr_grpo_aggregate, token_weights  # noqa: E402
from rlvr.objectives import aggregate_loss, group_advantages  # noqa: E402


def test_advantage_hand_example():
    # Nhóm [1, 0, 0, 1]: mean = 0.5 -> A = r - 0.5 = [0.5, -0.5, -0.5, 0.5].
    # GRPO chia thêm std mẫu (≈0.57735) + 1e-4 -> ±0.86588.
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == pytest.approx([0.5, -0.5, -0.5, 0.5])
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo[0] == pytest.approx(0.865875430, abs=1e-8)


def test_question_level_bias_removed():
    # Nhóm khó: 1 đúng / 8. mean = 1/8.
    #   Dr. GRPO: A_đúng = 1 - 0.125 = 0.875.
    #   GRPO: std mẫu = sqrt(8 * 0.125 * 0.875 / 7) = sqrt(0.125) ≈ 0.35355
    #         -> A_đúng = 0.875 / (0.35355 + 1e-4) ≈ 2.4742 (phóng đại ~2.8 lần).
    hard = [1, 0, 0, 0, 0, 0, 0, 0]
    assert dr_grpo_advantages(hard, 8)[0] == pytest.approx(0.875)
    grpo, _ = group_advantages(hard, 8)
    assert grpo[0] == pytest.approx(0.875 / (0.125 ** 0.5 + 1e-4))
    # Nhóm vừa sức 4/8: Dr. GRPO A_đúng = 0.5, GRPO = 0.5 / (sqrt(8/28) + 1e-4) ≈ 0.9352.
    mid = [1, 1, 1, 1, 0, 0, 0, 0]
    assert dr_grpo_advantages(mid, 8)[0] == pytest.approx(0.5)
    # Tỷ lệ advantage nhóm khó / nhóm vừa: Dr. GRPO = 1.75, GRPO ≈ 2.65 (lệch về nhóm std nhỏ).
    assert dr_grpo_advantages(hard, 8)[0] / dr_grpo_advantages(mid, 8)[0] == pytest.approx(1.75)


def test_aggregate_hand_example_vs_grpo_dapo():
    # per_token [[-1], [1, 1, 1]], mask toàn 1, L_max = 4.
    #   GRPO: mean(-1, 1) = 0.0 · DAPO: (−1 + 3) / 4 token = 0.5
    #   Dr. GRPO: (−1 + 3) / (2 completion * 4) = 0.25
    per_token, mask = [[-1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 1]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate(per_token, mask, 4) == pytest.approx(0.25)


def test_aggregate_respects_mask():
    # Token thứ hai bị mask: (2 + 4) / (2 * 3) = 1.0
    assert dr_grpo_aggregate([[2.0, 100.0], [4.0]], [[1, 0], [1]], 3) == pytest.approx(1.0)


def test_length_bias_hand_example():
    # Hai completion dài 2 và 8 token, N = 2, L_max = 8.
    #   GRPO: 1/(2*2) = 0.25 và 1/(2*8) = 0.0625 -> token của completion dài nhẹ gấp 4.
    #   DAPO: 1/10 cho mọi token · Dr. GRPO: 1/16 cho mọi token.
    assert token_weights([2, 8], "grpo") == pytest.approx([0.25, 0.0625])
    assert token_weights([2, 8], "dapo") == pytest.approx([0.1, 0.1])
    assert token_weights([2, 8], "dr_grpo", 8) == pytest.approx([0.0625, 0.0625])


def test_empty_and_invalid():
    assert dr_grpo_aggregate([], [], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0]], [[1]], 0)
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0, 2.0]], [[1, 1]], 1)
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0]], [[True]], 4)
