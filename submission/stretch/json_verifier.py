"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng (chặt như C1, nhưng cho đầu ra có cấu trúc):
- Toàn bộ completion (sau khi bỏ whitespace hai đầu) là đúng MỘT object JSON.
- Object có đúng một khóa "net_quantity", không có khóa thừa.
- Không có khóa trùng ở bất kỳ cấp nào (json chuẩn của Python giữ giá trị cuối,
  nên model có thể "rải" nhiều đáp án: {"net_quantity": 7, "net_quantity": 12}).
- Giá trị là số nguyên JSON: không nhận bool (True là int trong Python),
  không nhận float (12.0, 1e1), không nhận chuỗi ("12"), không nhận null,
  NaN hay Infinity.
- Completion bị cắt (truncated=True) luôn nhận 0.0.
- answer phải là str số nguyên chuẩn C0.

Chỉ dùng thư viện chuẩn.
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")
FIELD = "net_quantity"


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey("duplicate key")
    return dict(pairs)


def _reject_constant(name):
    # json.loads mặc định nhận NaN, Infinity, -Infinity (không hợp lệ theo RFC 8259).
    raise ValueError(f"non-standard constant {name}")


def _reject_float(text):
    raise ValueError(f"float {text}")


def parse_json_answer(text):
    """Trả int nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        obj = json.loads(
            text.strip(),
            object_pairs_hook=_no_duplicates,
            parse_constant=_reject_constant,
            parse_float=_reject_float,
        )
    except ValueError:  # gồm JSONDecodeError và _DuplicateKey
        return None
    if not isinstance(obj, dict) or set(obj) != {FIELD}:
        return None
    value = obj[FIELD]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json(text, answer, truncated=False) -> float:
    """1.0 nếu completion đúng hợp đồng JSON và net_quantity == answer, ngược lại 0.0."""
    if not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None:
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and str(value) == answer else 0.0
