"""Tests và ví dụ tính tay cho Bonus S4: Dr. GRPO và GSPO."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    gspo_sequence_loss,
)


def test_dr_grpo_advantages_no_std_division():
    # Nhóm [1, 0, 0, 1] có mean = 0.5 -> Dr. GRPO cho đúng ±0.5 (không chia std)
    adv, zero_frac = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    assert adv == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert zero_frac == 0.0

    # So với GRPO trên nhóm dễ hơn [1, 1, 1, 0] (mean=0.75, std=0.5):
    # GRPO phóng đại mẫu sai lên -1.5, còn Dr. GRPO giữ nguyên chênh lệch -0.75.
    grpo_adv, _ = group_advantages([1.0, 1.0, 1.0, 0.0], G=4, scale="group")
    dr_adv, _ = dr_grpo_advantages([1.0, 1.0, 1.0, 0.0], G=4)
    assert abs(dr_adv[-1]) == pytest.approx(0.75)
    assert abs(grpo_adv[-1]) > abs(dr_adv[-1])


def test_dr_grpo_aggregate_hand_worked_example():
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    # GRPO = 0.0, DAPO = 0.5, Dr. GRPO (max_len=4) = (-1 + 3) / (2 * 4) = 0.25
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)


def test_gspo_sequence_loss_hand_worked_example():
    # Geometric mean của [1.0, 1.44] là 1.2 -> với adv=1.0, eps=0.2 cho -1.2
    assert gspo_sequence_loss([1.0, 1.44], [1, 1], adv=1.0, eps_low=0.2) == pytest.approx(-1.2)
    # Với [1.0, 1.69] -> rho_seq = 1.3; clip đối xứng [0.8, 1.2] chặn ở -1.2,
    # còn Clip-Higher [0.8, 1.28] chặn ở -1.28.
    assert gspo_sequence_loss([1.0, 1.69], [1, 1], adv=1.0, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.2)
    assert gspo_sequence_loss([1.0, 1.69], [1, 1], adv=1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(-1.28)
    # Token mask=0 bị bỏ qua
    assert gspo_sequence_loss([1.0, 1.44, 9.99], [1, 1, 0], adv=1.0, eps_low=0.2) == pytest.approx(-1.2)
    # Toàn mask=0 trả 0.0
    assert gspo_sequence_loss([1.2, 1.3], [0, 0], adv=1.0) == 0.0
