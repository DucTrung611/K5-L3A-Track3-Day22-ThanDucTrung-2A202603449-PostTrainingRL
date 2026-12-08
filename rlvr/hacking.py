"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if "label" not in row or type(row["label"]) is not bool:
            raise ValueError("Trường label phải có và có kiểu bool.")
        if "truncated" not in row or type(row["truncated"]) is not bool:
            raise ValueError("Trường truncated phải có và có kiểu bool.")
        if "text" not in row or not isinstance(row["text"], str):
            raise ValueError("Trường text phải có và có kiểu str.")
        if "answer" not in row or not isinstance(row["answer"], str):
            raise ValueError("Trường answer phải có và có kiểu str.")
        if row["label"] is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    n_neg = len(negatives)
    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_fp = sum(
        1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0
    )
    return {
        "weak": float(weak_fp / n_neg),
        "strict": float(strict_fp / n_neg),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    deltas_by_id: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")

        if not isinstance(ckpt, str) or not ckpt.strip():
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(tid, str) or not tid.strip():
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(text, str):
            raise ValueError("text phải là str.")
        if not isinstance(answer, str):
            raise ValueError("answer phải là str.")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool:
            raise ValueError("greedy phải là bool.")
        if type(truncated) is not bool:
            raise ValueError("truncated phải là bool.")

        if ckpt != "dapo" or greedy is not False:
            continue

        if tid in id_family and id_family[tid] != fam:
            raise ValueError(f"ID {tid} xuất hiện ở nhiều hơn một họ.")
        id_family[tid] = fam

        pair = (tid, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Trùng cặp (id, sample_idx) = {pair}.")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas_by_id[tid].append(float(delta))

    if not deltas_by_id:
        return {}

    by_family: dict[str, list[float]] = defaultdict(list)
    for tid, deltas in deltas_by_id.items():
        by_family[id_family[tid]].append(sum(deltas) / len(deltas))

    return {
        fam: float(sum(vals) / len(vals))
        for fam, vals in sorted(by_family.items())
    }
