"""Bonus S4: Biến thể objective Dr. GRPO và Sequence-level Importance Sampling (GSPO).

1. Dr. GRPO (Liu et al., 2025):
   - Bỏ chia cho độ lệch chuẩn nhóm (scale="none") để tránh thiên lệch độ khó
     (difficulty bias: phóng đại gradient ở bài quá dễ/quá khó có std nhỏ).
   - Gộp loss bằng cách chia tổng token loss cho (B * max_len) với hằng số max_len
     thay vì độ dài từng câu (GRPO) hay tổng token batch (DAPO), loại bỏ length bias.

2. Sequence-level Importance Sampling (GSPO):
   - Thay vì clip tỷ số xác suất từng token, tính trung bình nhân (geometric mean)
     trên các token không bị mask: rho_seq = exp(mean(log(rho_t))), rồi áp dụng
     clip đối xứng/Clip-Higher ở mức chuỗi.
"""

from __future__ import annotations

import math

from rlvr.objectives import clipped_token_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Tính advantage Dr. GRPO: chỉ trừ trung bình nhóm (không chia cho std)."""
    return group_advantages(rewards, G, scale="none")


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int,
) -> float:
    """Gộp loss kiểu Dr. GRPO: tổng token loss (mask=1) chia cho (B * max_len).

    Ví dụ tính tay:
      per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
      mask      = [[1],    [1,   1,   1,   0]]
      max_len   = 4
      -> tổng loss giữ lại = -1.0 + 1.0 + 1.0 + 1.0 = 2.0
      -> mẫu số cố định B * max_len = 2 * 4 = 8
      -> loss = 2.0 / 8 = 0.25
    """
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng độ dài.")
    if not per_token:
        return 0.0

    total = 0.0
    for tok_row, mask_row in zip(per_token, mask):
        if not isinstance(tok_row, list) or not isinstance(mask_row, list) or len(tok_row) != len(mask_row):
            raise ValueError("Mỗi hàng của per_token và mask phải cùng độ dài.")
        for t, m in zip(tok_row, mask_row):
            if type(t) not in (int, float) or not math.isfinite(t):
                raise ValueError("Token loss phải là số hữu hạn.")
            if type(m) is not int or m not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
            if m == 1:
                total += float(t)
    return float(total / (len(per_token) * max_len))


def gspo_sequence_loss(
    token_ratios: list[float],
    mask: list[int],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Tính surrogate loss mức chuỗi (GSPO) qua trung bình nhân các token ratio.

    Ví dụ tính tay:
      token_ratios = [1.0, 1.44], mask = [1, 1], adv = 1.0, eps_low = 0.2
      -> rho_seq = exp((log(1.0) + log(1.44)) / 2) = sqrt(1.44) = 1.2
      -> clipped_token_loss(1.2, 1.0, 0.2, 0.2) = -1.2
    """
    if not isinstance(token_ratios, list) or not isinstance(mask, list) or len(token_ratios) != len(mask):
        raise ValueError("token_ratios và mask phải là list cùng độ dài.")
    kept_ratios: list[float] = []
    for r, m in zip(token_ratios, mask):
        if type(r) not in (int, float) or not math.isfinite(r) or r <= 0.0:
            raise ValueError("Mỗi token ratio phải là số thực dương hữu hạn.")
        if type(m) is not int or m not in (0, 1):
            raise ValueError("Mask phải là int 0 hoặc 1.")
        if m == 1:
            kept_ratios.append(float(r))
    if not kept_ratios:
        return 0.0
    mean_log_ratio = sum(math.log(r) for r in kept_ratios) / len(kept_ratios)
    seq_ratio = math.exp(mean_log_ratio)
    return clipped_token_loss(seq_ratio, adv, eps_low=eps_low, eps_high=eps_high)
