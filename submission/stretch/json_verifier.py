"""Bonus S3: Strict JSON verifier for net_quantity outputs.

Chặn khóa trùng (duplicate keys), giá trị bool (true/false), kiểu không phải int
(float, str, null), JSON không phải object, hằng số phi chuẩn (NaN/Infinity)
và completion bị cắt ngang (truncated=True).
"""

from __future__ import annotations

import json
import re

_CANONICAL_INT_RE = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Phát hiện khóa trùng trong JSON: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> None:
    raise ValueError(f"Hằng số JSON không hợp lệ: {token!r}")


def parse_json_net_quantity(text: str) -> int | None:
    """Parse JSON object hợp lệ có trường 'net_quantity' kiểu int (không nhận bool)."""
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, TypeError):
        return None

    if not isinstance(data, dict) or "net_quantity" not in data:
        return None

    value = data["net_quantity"]
    # Trong Python, isinstance(True, int) là True nên phải kiểm tra type(value) is int.
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm đầu ra JSON cho bài toán tồn kho ròng.

    Trả 1.0 nếu JSON hợp lệ, không trùng khóa, không bị cắt ngang,
    trường 'net_quantity' là số nguyên thuần (không phải bool/float/str)
    và khớp với answer chuẩn C0; ngược lại trả 0.0.
    """
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    parsed = parse_json_net_quantity(text)
    if parsed is None:
        return 0.0
    return 1.0 if parsed == int(answer) else 0.0
