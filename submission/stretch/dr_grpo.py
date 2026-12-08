"""S4 · Biến thể objective: Dr. GRPO ("GRPO Done Right", Liu et al., 2025).

Dr. GRPO bỏ hai chuẩn hóa của GRPO mà bài báo chỉ ra là gây thiên lệch:
1. Advantage không chia std nhóm: A_i = r_i - mean(r). Chia std làm nhóm gần
   như toàn đúng/toàn sai (std nhỏ) bị phóng đại gradient (question-level bias).
   Tương đương group_advantages(..., scale="none") ở rlvr/objectives.py.
2. Loss không chia độ dài từng completion: tổng loss token được giữ chia cho
   hằng số (số completion * max_completion_length). GRPO chia |o_i| nên completion
   SAI mà dài bị phạt nhẹ hơn trên mỗi token -> khuyến khích trả lời sai dài dòng
   (length bias). DAPO chia tổng số token của batch, vẫn phụ thuộc độ dài batch.

Ở Dr. GRPO, trọng số của mỗi token là 1 / (N * L_max), không phụ thuộc độ dài
của completion hay của batch.
"""

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards, G):
    """Advantage Dr. GRPO: chỉ trừ trung bình nhóm, không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_aggregate(per_token, mask, max_completion_length):
    """Tổng loss của token có mask=1 chia cho len(per_token) * max_completion_length.

    Kiểm tra dữ liệu như aggregate_loss ở rlvr/objectives.py. List rỗng trả 0.0.
    """
    if isinstance(max_completion_length, bool) or not isinstance(max_completion_length, int) \
            or max_completion_length <= 0:
        raise ValueError("max_completion_length phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng độ dài.")
    total = 0.0
    for losses, bits in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(bits, list) or len(losses) != len(bits):
            raise ValueError("Mỗi hàng per_token và mask phải cùng độ dài.")
        if len(losses) > max_completion_length:
            raise ValueError("Completion dài hơn max_completion_length.")
        if not all(_is_number(x) for x in losses):
            raise ValueError("Token loss phải là số hữu hạn.")
        if not all(isinstance(b, int) and not isinstance(b, bool) and b in (0, 1) for b in bits):
            raise ValueError("mask chỉ gồm int 0 hoặc 1.")
        total += sum(x for x, b in zip(losses, bits) if b == 1)
    if not per_token:
        return 0.0
    return float(total / (len(per_token) * max_completion_length))


def token_weights(lengths, loss_type, max_completion_length=None):
    """Trọng số gradient của một token trong completion i (mọi token đều mask=1).

    grpo: 1 / (N * |o_i|) · dapo: 1 / sum|o_j| · dr_grpo: 1 / (N * L_max).
    Dùng để minh họa length bias; trả list cùng thứ tự với lengths.
    """
    n = len(lengths)
    if loss_type == "grpo":
        return [1.0 / (n * length) for length in lengths]
    if loss_type == "dapo":
        total = sum(lengths)
        return [1.0 / total for _ in lengths]
    if loss_type == "dr_grpo":
        return [1.0 / (n * max_completion_length) for _ in lengths]
    raise ValueError("loss_type phải là grpo, dapo hoặc dr_grpo.")
