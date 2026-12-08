"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int.")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương.")
    if type(seed) is not int:
        raise ValueError("seed phải là int.")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng.")

    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    deltas_all: list[float] = []

    for task_id in sorted(a.keys()):
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("ID phải là str khác rỗng.")
        va = a[task_id]
        vb = b[task_id]
        fam = families[task_id]
        if not _is_finite_number(va) or not _is_finite_number(vb):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Tên họ trong families phải là str khác rỗng.")
        delta = float(va) - float(vb)
        by_family[fam].append((task_id, delta))
        deltas_all.append(delta)

    family_deltas: list[list[float]] = [
        [d for _, d in by_family[fam]] for fam in sorted(by_family.keys())
    ]

    total_n = len(deltas_all)
    point = sum(deltas_all) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        boot_means.append(acc / total_n)

    boot_means.sort()
    lo_idx = max(0, min(iters - 1, math.ceil(0.025 * iters) - 1))
    hi_idx = max(0, min(iters - 1, math.ceil(0.975 * iters) - 1))
    return (float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if isinstance(k_list, (str, bytes)):
        raise ValueError("k_list không hợp lệ.")
    try:
        ks = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list phải là dãy int dương.") from exc
    if not ks or any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải là dãy int dương duy nhất và khác rỗng.")

    if not rows:
        return {}

    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    pair_family: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = defaultdict(set)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt.strip():
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(tid, str) or not tid.strip():
            raise ValueError("id phải là str khác rỗng.")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm.")

        key = (ckpt, tid)
        if key in pair_family and pair_family[key] != fam:
            raise ValueError(f"Cặp ({ckpt}, {tid}) có nhiều hơn một family.")
        pair_family[key] = fam
        if sample_idx in pair_sample_idxs[key]:
            raise ValueError(f"Trùng sample_idx={sample_idx} cho ({ckpt}, {tid}).")
        pair_sample_idxs[key].add(sample_idx)
        grouped[ckpt][tid].append(row)

    max_k = max(ks)
    for ckpt, by_id in grouped.items():
        for tid, id_rows in by_id.items():
            n_greedy = sum(1 for r in id_rows if r["greedy"])
            n_sampled = len(id_rows) - n_greedy
            if n_greedy != 1:
                raise ValueError(f"Cặp ({ckpt}, {tid}) phải có đúng 1 mẫu greedy.")
            if n_sampled < 1:
                raise ValueError(f"Cặp ({ckpt}, {tid}) phải có ít nhất 1 mẫu thường.")
            if max_k > n_sampled:
                raise ValueError(f"k={max_k} vượt quá số mẫu thường {n_sampled} của ({ckpt}, {tid}).")

    def _compute_metrics(by_id_map: dict[str, list[dict]]) -> dict[str, float]:
        stats: dict[str, float] = {}
        num_ids = len(by_id_map)
        for k in ks:
            pass_sum = 0.0
            for id_rows in by_id_map.values():
                sampled = [r for r in id_rows if not r["greedy"]]
                c = sum(r["correct"] for r in sampled)
                pass_sum += pass_at_k(len(sampled), c, k)
            stats[f"pass_at_{k}"] = float(pass_sum / num_ids)

        greedy_rows = [r for id_rows in by_id_map.values() for r in id_rows if r["greedy"]]
        all_rows = [r for id_rows in by_id_map.values() for r in id_rows]
        stats["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
        stats["format_rate"] = float(sum(1 for r in all_rows if r["formatted"]) / len(all_rows))
        stats["truncation_rate"] = float(sum(1 for r in all_rows if r["truncated"]) / len(all_rows))
        stats["mean_length"] = float(sum(r["length"] for r in all_rows) / len(all_rows))
        return stats

    result: dict = {}
    for ckpt in sorted(grouped.keys()):
        by_id = grouped[ckpt]
        ckpt_stats = _compute_metrics(by_id)
        fams: dict[str, dict[str, list[dict]]] = defaultdict(dict)
        for tid, id_rows in by_id.items():
            fams[pair_family[(ckpt, tid)]][tid] = id_rows
        ckpt_stats["by_family"] = {
            fam: _compute_metrics(fams[fam]) for fam in sorted(fams.keys())
        }
        result[ckpt] = ckpt_stats

    return result
