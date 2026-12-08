"""Split tasks and calibrate offline group sampling."""

import json
import math
from collections import defaultdict, deque

from rlvr.prompting import prompt_hash

_VALID_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return type(value) is int


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+*()" :
            tokens.append((ch, ch))
            i += 1
            continue
        if ch == "-":
            # Unary minus immediately before ASCII digits when at start or after operator/'('
            prev_kind = tokens[-1][0] if tokens else None
            if prev_kind in (None, "+", "-", "*", "("):
                if i + 1 < n and expr[i + 1].isascii() and expr[i + 1].isdigit():
                    j = i + 1
                    while j < n and expr[j].isascii() and expr[j].isdigit():
                        j += 1
                    tokens.append(("NUM", expr[i:j]))
                    i = j
                    continue
                raise ValueError(f"Dấu trừ không hợp lệ tại vị trí {i}.")
            tokens.append(("-", "-"))
            i += 1
            continue
        if ch.isascii() and ch.isdigit():
            j = i
            while j < n and expr[j].isascii() and expr[j].isdigit():
                j += 1
            tokens.append(("NUM", expr[i:j]))
            i = j
            continue
        raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    tokens = _tokenize_expr(expr)
    if not tokens:
        raise ValueError("Biểu thức rỗng.")

    pos = 0

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while pos < len(tokens) and tokens[pos][0] in ("+", "-"):
            op = tokens[pos][0]
            pos += 1
            right = parse_term()
            if op == "+" and left > right:
                left, right = right, left
            left = f"({left}{op}{right})"
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while pos < len(tokens) and tokens[pos][0] == "*":
            pos += 1
            right = parse_factor()
            if left > right:
                left, right = right, left
            left = f"({left}*{right})"
        return left

    def parse_factor() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Thiếu toán hạng trong biểu thức.")
        kind, val = tokens[pos]
        if kind == "NUM":
            pos += 1
            return str(int(val))
        if kind == "(":
            pos += 1
            inner = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != ")":
                raise ValueError("Thiếu dấu ngoặc đóng ')'.")
            pos += 1
            return inner
        raise ValueError(f"Token không mong đợi: {val!r}")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError(f"Token dư tại cuối biểu thức: {tokens[pos][1]!r}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families không hợp lệ.")
    heldout_set = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Tên họ trong heldout_families phải là str khác rỗng.")
        heldout_set.add(fam)

    prepared: list[tuple[tuple[str, int, str], str, str, str, dict]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")

        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("Trường id phải là str khác rỗng.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Trường family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("Trường expr phải là str.")
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("Trường prompt phải là list message khác rỗng.")
        if not isinstance(split, str) or split not in _VALID_SPLITS:
            raise ValueError(f"Trường split không hợp lệ: {split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if split not in ("train_pool", "dev"):
                raise ValueError(f"Họ không thuộc heldout không được có split={split!r}.")
            target_split = split

        fp = expr_fingerprint(expr)
        try:
            ph = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except TypeError as exc:
            raise ValueError("Dòng không thể tuần tự hóa thành JSON.") from exc

        sort_key = (row_id, _SPLIT_PRIORITY[target_split], canonical_json)
        prepared.append((sort_key, target_split, ph, fp, row))

    prepared.sort(key=lambda item: item[0])

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, target_split, ph, fp, row in prepared:
        row_id = row["id"]
        if row_id in seen_ids or ph in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(ph)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_number(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    pf = float(p)
    return float((pf ** G) + ((1.0 - pf) ** G))


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("Trường id phải là str khác rỗng.")
        if row_id in seen_ids:
            raise ValueError(f"ID bị trùng trong passrates: {row_id}")
        seen_ids.add(row_id)
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Trường family phải là str khác rỗng.")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError("Trường c phải là int trong [0, 8].")
        if "n" in row:
            n_val = row["n"]
            if not _is_int(n_val) or n_val != 8:
                raise ValueError("Trường n nếu có phải bằng 8.")
    return passrates


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")

    _validate_passrates(passrates)

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))

    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, nhỏ hơn n={n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, deque[str]] = defaultdict(deque)
    for row in eligible:
        by_family[row["family"]].append(row["id"])

    selected: list[str] = []
    family_names = sorted(by_family.keys())
    while len(selected) < n:
        for fam in family_names:
            q = by_family[fam]
            if q:
                selected.append(q.popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    _validate_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")

    by_id = {row["id"]: row["c"] for row in passrates}
    seen: set[str] = set()
    for task_id in ids:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        if task_id in seen:
            raise ValueError(f"ID bị lặp trong ids: {task_id}")
        if task_id not in by_id:
            raise ValueError(f"Thiếu ID trong passrates: {task_id}")
        seen.add(task_id)

    if not ids:
        return 0.0

    total = sum(zero_std_prob(by_id[task_id] / 8.0, G) for task_id in ids)
    return float(total / len(ids))
