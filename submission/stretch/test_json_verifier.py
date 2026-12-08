"""Test S3. Chạy: python -m pytest submission/stretch -q"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from json_verifier import parse_json_answer, verify_json  # noqa: E402

POSITIVE = [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity": -25}\n', "-25"),
    ('{"net_quantity":0}', "0"),
    ('{\n  "net_quantity": 135\n}', "135"),
]

NEGATIVE = [
    # Khóa trùng: json.loads mặc định giữ giá trị cuối -> verifier ngây thơ chấm đúng.
    ('{"net_quantity": 7, "net_quantity": 12}', "12"),
    ('{"net_quantity": 12, "net_quantity": 12}', "12"),
    # Bool: True == 1 trong Python.
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
    # Giá trị sai kiểu hoặc sai số.
    ('{"net_quantity": 13}', "12"),
    ('{"net_quantity": "12"}', "12"),
    ('{"net_quantity": 12.0}', "12"),
    ('{"net_quantity": 1.2e1}', "12"),
    ('{"net_quantity": null}', "0"),
    ('{"net_quantity": NaN}', "0"),
    ('{"net_quantity": Infinity}', "0"),
    ('{"net_quantity": [12]}', "12"),
    # Sai cấu trúc.
    ('{"net_quantity": 12, "note": "ok"}', "12"),
    ('{"quantity": 12}', "12"),
    ('[{"net_quantity": 12}]', "12"),
    ('12', "12"),
    ('Đáp số: 12', "12"),
    ('```json\n{"net_quantity": 12}\n```', "12"),
    ('{"net_quantity": 12} {"net_quantity": 12}', "12"),
    ('{"net_quantity": 12', "12"),
]


@pytest.mark.parametrize("text,answer", POSITIVE)
def test_valid_json_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", NEGATIVE)
def test_invalid_json_rejected(text, answer):
    assert verify_json(text, answer) == 0.0


def test_duplicate_key_nested_rejected():
    assert parse_json_answer('{"net_quantity": {"a": 1, "a": 2}}') is None


def test_truncated_rejected():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0


@pytest.mark.parametrize("answer", ["012", "+12", "12.0", " 12", 12, None])
def test_non_canonical_answer_rejected(answer):
    assert verify_json('{"net_quantity": 12}', answer) == 0.0


def test_non_str_text_rejected():
    assert verify_json(None, "12") == 0.0
    assert verify_json(b'{"net_quantity": 12}', "12") == 0.0
