"""Exhaustive single-peptide local neighborhood generation and domain-pruned optimization."""
from __future__ import annotations

import math
from typing import Any

from .excel_io import is_canonical, normalize_sequence

AA_20 = "ACDEFGHIKLMNPQRSTVWY"
AA_NO_CP = "ADEFGHIKLMNQRSTVWY"
OPTIMIZE_MODES = ("sub1", "indel1", "indel1_sub1")
MAX_OPTIMIZE_VARIANTS = 120000
ESTIMATED_SEQS_PER_SEC = 310.0


def _length_eligible(length: int, target_modules: list[str], direction_map: dict[str, dict[str, Any]]) -> bool:
    if length < 1 or length > 1022:
        return False
    for mid in target_modules:
        cfg = direction_map.get(mid)
        if not cfg:
            continue
        low, high = cfg["training_length"]
        if low <= length <= high:
            return True
    return False


def _only_f24_at_length(length: int, target_modules: list[str], direction_map: dict[str, dict[str, Any]]) -> bool:
    eligible = []
    for mid in target_modules:
        cfg = direction_map.get(mid)
        if not cfg:
            continue
        low, high = cfg["training_length"]
        if low <= length <= high:
            eligible.append(mid)
    return eligible == ["F24"]


def _is_applicable_for_any(seq: str, target_modules: list[str], direction_map: dict[str, dict[str, Any]]) -> bool:
    length = len(seq)
    for mid in target_modules:
        cfg = direction_map.get(mid)
        if not cfg:
            continue
        if mid == "F24":
            if length == 12 and "C" not in seq and "P" not in seq:
                return True
        else:
            low, high = cfg["training_length"]
            if low <= length <= high:
                return True
    return False


def _unapplicable_reason(
    seed: str,
    mode: str,
    target_modules: list[str],
    direction_map: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    length = len(seed)
    target_names_zh = "、".join(direction_map[m]["title"] for m in target_modules if m in direction_map)
    target_names_en = ", ".join(direction_map[m]["title_en"] for m in target_modules if m in direction_map)
    if mode in ("indel1", "indel1_sub1") and length <= 1:
        return (
            "序列长度为 1 aa，无法执行缺失或组合微调",
            "Sequence length 1 aa cannot support deletion or combined edits.",
        )
    if target_modules == ["F24"]:
        cp_cnt = sum(1 for ch in seed if ch in ("C", "P"))
        if mode == "sub1":
            if length != 12:
                return (
                    f"微塑料吸附仅支持 12 aa；当前序列为 {length} aa，替换 1 位仍为 {length} aa",
                    f"PS Microplastic requires 12 aa; 1-substitution keeps length {length} aa.",
                )
            if cp_cnt >= 2:
                return (
                    f"微塑料吸附要求不含 C/P；当前序列含 {cp_cnt} 个 C/P，仅替换 1 位无法全部消除",
                    f"PS Microplastic excludes C/P; {cp_cnt} C/P residues cannot be removed by 1 substitution.",
                )
        else:
            if length not in (11, 13):
                return (
                    f"微塑料吸附仅支持 12 aa；当前序列为 {length} aa，增/减 1 位后为 {length - 1}/{length + 1} aa",
                    f"PS Microplastic requires 12 aa; +/-1 indel yields {length - 1}/{length + 1} aa.",
                )
            return (
                f"微塑料吸附要求 12 aa 且不含 C/P；当前序列含过多 C/P（{cp_cnt} 个）无法在该模式下消除",
                f"Too many C/P residues ({cp_cnt}) to reach C/P-free 12-mer in this edit mode.",
            )
    bounds = [direction_map[m]["training_length"] for m in target_modules if m in direction_map]
    min_low = min(b[0] for b in bounds)
    max_high = max(b[1] for b in bounds)
    next_lens = f"{length} aa" if mode == "sub1" else f"{max(1, length - 1)}/{length + 1} aa"
    return (
        f"所选目标（{target_names_zh}）适用范围为 {min_low}–{max_high} aa；编辑后长度（{next_lens}）均超出范围",
        f"Targets ({target_names_en}) require {min_low}–{max_high} aa; edited lengths ({next_lens}) are outside range.",
    )


def generate_neighborhood_records(
    seed: str,
    mode: str,
    target_modules: list[str],
    direction_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Generate unique canonical neighborhood variants for `mode`, pruned to applicable targets."""
    seed = normalize_sequence(seed)
    if not is_canonical(seed):
        raise ValueError("请输入标准 20 种氨基酸序列（1–1022 aa）")
    if mode not in OPTIMIZE_MODES:
        raise ValueError(f"不支持的优化模式：{mode}")
    if not target_modules:
        raise ValueError("请至少选择一个优化目标方向")

    length = len(seed)
    seen: dict[str, dict[str, Any]] = {}

    def record(
        seq: str,
        *,
        edit_kind: str,
        edit_label: str,
        edit_ops: list[dict[str, Any]],
        highlight_indices: list[int],
        del_marker_index: int | None = None,
    ) -> None:
        if seq == seed or seq in seen:
            return
        if not _is_applicable_for_any(seq, target_modules, direction_map):
            return
        seen[seq] = {
            "id": edit_label,
            "sequence": seq,
            "edit_kind": edit_kind,
            "edit_label": edit_label,
            "edit_ops": edit_ops,
            "highlight_indices": highlight_indices,
            "del_marker_index": del_marker_index,
        }

    if mode == "sub1":
        if _length_eligible(length, target_modules, direction_map):
            alpha = AA_NO_CP if _only_f24_at_length(length, target_modules, direction_map) else AA_20
            for i in range(length):
                orig = seed[i]
                for aa in alpha:
                    if aa == orig:
                        continue
                    seq = seed[:i] + aa + seed[i + 1 :]
                    record(
                        seq,
                        edit_kind="sub",
                        edit_label=f"{orig}{i + 1}{aa}",
                        edit_ops=[{"op": "sub", "pos": i + 1, "from": orig, "to": aa}],
                        highlight_indices=[i],
                    )
        return list(seen.values())

    if mode == "indel1":
        if length > 1 and _length_eligible(length - 1, target_modules, direction_map):
            for i in range(length):
                seq = seed[:i] + seed[i + 1 :]
                record(
                    seq,
                    edit_kind="del",
                    edit_label=f"-{seed[i]}{i + 1}",
                    edit_ops=[{"op": "del", "pos": i + 1, "from": seed[i]}],
                    highlight_indices=[],
                    del_marker_index=i,
                )
        if _length_eligible(length + 1, target_modules, direction_map):
            alpha = AA_NO_CP if _only_f24_at_length(length + 1, target_modules, direction_map) else AA_20
            for g in range(length + 1):
                for aa in alpha:
                    seq = seed[:g] + aa + seed[g:]
                    record(
                        seq,
                        edit_kind="ins",
                        edit_label=f"+{aa}@N" if g == 0 else f"+{aa}@{g}",
                        edit_ops=[{"op": "ins", "gap": g, "to": aa}],
                        highlight_indices=[g],
                    )
        return list(seen.values())

    # Mode 3: indel1_sub1 (1 indel AND 1 substitution, excluding 0-edit and 1-edit neighbors)
    one_edit_seqs: set[str] = {seed}
    for i in range(length):
        if length > 1:
            one_edit_seqs.add(seed[:i] + seed[i + 1 :])
        for aa in AA_20:
            one_edit_seqs.add(seed[:i] + aa + seed[i + 1 :])
    for g in range(length + 1):
        for aa in AA_20:
            one_edit_seqs.add(seed[:g] + aa + seed[g:])

    if length >= 3 and _length_eligible(length - 1, target_modules, direction_map):
        alpha_del = AA_NO_CP if _only_f24_at_length(length - 1, target_modules, direction_map) else AA_20
        for i in range(length):
            for j in range(length):
                if j == i:
                    continue
                orig_j = seed[j]
                for b in alpha_del:
                    if b == orig_j:
                        continue
                    chars = [b if k == j else seed[k] for k in range(length) if k != i]
                    seq = "".join(chars)
                    if seq in one_edit_seqs or seq in seen:
                        continue
                    if not _is_applicable_for_any(seq, target_modules, direction_map):
                        continue
                    sub_new_idx = j if j < i else j - 1
                    seen[seq] = {
                        "id": f"-{seed[i]}{i + 1} · {orig_j}{j + 1}{b}",
                        "sequence": seq,
                        "edit_kind": "del_sub",
                        "edit_label": f"-{seed[i]}{i + 1} · {orig_j}{j + 1}{b}",
                        "edit_ops": [
                            {"op": "del", "pos": i + 1, "from": seed[i]},
                            {"op": "sub", "pos": j + 1, "from": orig_j, "to": b},
                        ],
                        "highlight_indices": [sub_new_idx],
                        "del_marker_index": i,
                    }

    if _length_eligible(length + 1, target_modules, direction_map):
        alpha_ins = AA_NO_CP if _only_f24_at_length(length + 1, target_modules, direction_map) else AA_20
        for g in range(length + 1):
            for a in alpha_ins:
                for j in range(length):
                    orig_j = seed[j]
                    for b in alpha_ins:
                        if b == orig_j:
                            continue
                        chars = list(seed)
                        chars[j] = b
                        chars.insert(g, a)
                        seq = "".join(chars)
                        if seq in one_edit_seqs or seq in seen:
                            continue
                        if not _is_applicable_for_any(seq, target_modules, direction_map):
                            continue
                        sub_new_idx = j if j < g else j + 1
                        ins_tag = f"+{a}@N" if g == 0 else f"+{a}@{g}"
                        seen[seq] = {
                            "id": f"{ins_tag} · {orig_j}{j + 1}{b}",
                            "sequence": seq,
                            "edit_kind": "ins_sub",
                            "edit_label": f"{ins_tag} · {orig_j}{j + 1}{b}",
                            "edit_ops": [
                                {"op": "ins", "gap": g, "to": a},
                                {"op": "sub", "pos": j + 1, "from": orig_j, "to": b},
                            ],
                            "highlight_indices": sorted([g, sub_new_idx]),
                            "del_marker_index": None,
                        }

    return list(seen.values())


def generate_multi_neighborhood_records(
    seed: str,
    modes: list[str],
    target_modules: list[str],
    direction_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine and deduplicate neighborhood variants across multiple selected edit modes."""
    ordered = [m for m in OPTIMIZE_MODES if m in set(modes)]
    if not ordered:
        raise ValueError("请至少选择一个编辑范围")
    if len(ordered) == 1:
        return generate_neighborhood_records(seed, ordered[0], target_modules, direction_map)

    seen_seq: set[str] = set()
    combined: list[dict[str, Any]] = []
    for m in ordered:
        for rec in generate_neighborhood_records(seed, m, target_modules, direction_map):
            seq = rec["sequence"]
            if seq in seen_seq:
                continue
            seen_seq.add(seq)
            combined.append(rec)
    return combined


def preview_neighborhood(
    seed: str,
    target_modules: list[str],
    direction_map: dict[str, dict[str, Any]],
    *,
    encoder_configured: bool,
    max_variants: int = MAX_OPTIMIZE_VARIANTS,
) -> dict[str, Any]:
    """Compute exact variant counts, estimated runtimes, and unavailability reasons per edit mode."""
    seed = normalize_sequence(seed)
    if not is_canonical(seed):
        raise ValueError("请输入标准 20 种氨基酸序列（1–1022 aa）")

    max_cap = max(1, int(max_variants))
    length = len(seed)
    modes_out: dict[str, dict[str, Any]] = {}

    for mode in OPTIMIZE_MODES:
        if not encoder_configured:
            modes_out[mode] = {
                "runnable": False,
                "variant_count": 0,
                "estimated_seconds": 0,
                "reason_zh": "未检测到本地模型，无法执行优化计算",
                "reason_en": "Local model is not configured.",
            }
            continue
        if not target_modules:
            modes_out[mode] = {
                "runnable": False,
                "variant_count": 0,
                "estimated_seconds": 0,
                "reason_zh": "请先选择至少一个优化目标方向",
                "reason_en": "Select at least one target direction.",
            }
            continue

        # Avoid materializing huge (>150k) indel1_sub1 sets just to report they exceed the local cap.
        if mode == "indel1_sub1":
            del_ok = length >= 3 and _length_eligible(length - 1, target_modules, direction_map)
            ins_ok = _length_eligible(length + 1, target_modules, direction_map)
            if not del_ok and not ins_ok:
                rz, re_ = _unapplicable_reason(seed, mode, target_modules, direction_map)
                modes_out[mode] = {
                    "runnable": False,
                    "variant_count": 0,
                    "estimated_seconds": 0,
                    "reason_zh": rz,
                    "reason_en": re_,
                }
                continue
            alpha_ins = 18 if (ins_ok and _only_f24_at_length(length + 1, target_modules, direction_map)) else 20
            alpha_del = 17 if (del_ok and _only_f24_at_length(length - 1, target_modules, direction_map)) else 19
            del_bound = (alpha_del * length * (length - 1)) if del_ok else 0
            ins_bound = (alpha_ins * (alpha_ins - 1) * length * (length + 1)) if ins_ok else 0
            if (del_bound + ins_bound) > int(max_cap * 1.6):
                est_approx = int((del_bound + ins_bound) * 0.8)
                modes_out[mode] = {
                    "runnable": False,
                    "variant_count": est_approx,
                    "estimated_seconds": math.ceil(est_approx / ESTIMATED_SEQS_PER_SEC),
                    "reason_zh": (
                        f"当前序列长度为 {length} aa，联合穷举预计约 {est_approx:,} 条候选"
                        f"（超过 {max_cap:,} 条单次上限），请选用「替换 1 位」/「增/减 1 位」或缩短序列"
                    ),
                    "reason_en": (
                        f"Combined search for {length} aa (~{est_approx:,} candidates) exceeds "
                        f"the {max_cap:,} limit."
                    ),
                }
                continue

        variants = generate_neighborhood_records(seed, mode, target_modules, direction_map)
        count = len(variants)
        if count == 0:
            rz, re_ = _unapplicable_reason(seed, mode, target_modules, direction_map)
            modes_out[mode] = {
                "runnable": False,
                "variant_count": 0,
                "estimated_seconds": 0,
                "reason_zh": rz,
                "reason_en": re_,
            }
        elif count > max_cap:
            modes_out[mode] = {
                "runnable": False,
                "variant_count": count,
                "estimated_seconds": math.ceil(count / ESTIMATED_SEQS_PER_SEC),
                "reason_zh": f"候选数量为 {count:,} 条，超过单次 {max_cap:,} 条上限",
                "reason_en": f"{count:,} candidates exceed the {max_cap:,} cap.",
            }
        else:
            est_sec = max(1, math.ceil(count / ESTIMATED_SEQS_PER_SEC))
            modes_out[mode] = {
                "runnable": True,
                "variant_count": count,
                "estimated_seconds": est_sec,
                "reason_zh": "",
                "reason_en": "",
            }

    # Also evaluate which individual directions have >= 1 editable length reachable across all 3 modes
    module_compat: dict[str, dict[str, Any]] = {}
    for mid, cfg in direction_map.items():
        if not encoder_configured:
            module_compat[mid] = {
                "runnable": False,
                "reason_zh": "未检测到本地模型，无法执行优化计算",
                "reason_en": "Local model is not configured.",
            }
            continue
        if mid == "F24":
            cp_cnt = sum(1 for ch in seed if ch in ("C", "P"))
            reachable = (
                (length == 12 and cp_cnt <= 2)
                or (length == 11 and cp_cnt <= 1)
                or (length == 13 and cp_cnt <= 2)
            )
            if reachable:
                module_compat[mid] = {"runnable": True, "reason_zh": "", "reason_en": ""}
            else:
                module_compat[mid] = {
                    "runnable": False,
                    "reason_zh": f"{cfg['title']}仅支持 12 aa 且不含 C/P；当前序列（{length} aa，含 {cp_cnt} 个 C/P）在 ±1 位邻域内无法到达",
                    "reason_en": f"{cfg['title_en']} requires C/P-free 12 aa, unreachable within +/-1 edit from {length} aa ({cp_cnt} C/P).",
                }
        else:
            low, high = cfg["training_length"]
            reachable_lens = {length, length + 1} | ({length - 1} if length > 1 else set())
            if any(low <= l <= high for l in reachable_lens):
                module_compat[mid] = {"runnable": True, "reason_zh": "", "reason_en": ""}
            else:
                module_compat[mid] = {
                    "runnable": False,
                    "reason_zh": f"{cfg['title']}适用长度为 {low}–{high} aa；当前 {length} aa 在 ±1 位范围内仍超出区间",
                    "reason_en": f"{cfg['title_en']} requires {low}–{high} aa; +/-1 edits around {length} aa remain outside.",
                }

    return {
        "sequence": seed,
        "length": length,
        "max_variants": max_cap,
        "modes": modes_out,
        "module_compatibility": module_compat,
    }
