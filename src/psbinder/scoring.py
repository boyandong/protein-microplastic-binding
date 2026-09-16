from __future__ import annotations

import heapq
import math
from statistics import mean

from .features import AROMATIC, HBOND, KYTE_DOOLITTLE, PKA_SIDE, VALID_AA, clamp, global_features, window_features
from .models import Hotspot, ProteinRecord, RankedProtein


def _score_window(features: dict[str, float], weights: dict[str, float]) -> float:
    return 100.0 * sum(features[name] * weight for name, weight in weights.items())


def _prefix(values: list[float]) -> list[float]:
    result = [0.0]
    for value in values:
        result.append(result[-1] + value)
    return result


def _standard_window_feature_factory(sequence: str, ph: float):
    """Return an O(1) window feature calculator for standard-AA sequences."""
    angle = math.radians(100.0)
    hydropathy = [KYTE_DOOLITTLE[aa] for aa in sequence]
    side_charge = []
    for aa in sequence:
        if aa in "HKR":
            side_charge.append(1.0 / (1.0 + 10 ** (ph - PKA_SIDE[aa])))
        elif aa in "DECY":
            side_charge.append(-1.0 / (1.0 + 10 ** (PKA_SIDE[aa] - ph)))
        else:
            side_charge.append(0.0)
    terminal_charge = 1.0 / (1.0 + 10 ** (ph - 8.0)) - 1.0 / (1.0 + 10 ** (3.1 - ph))
    hydro_prefix = _prefix(hydropathy)
    aromatic_prefix = _prefix([float(aa in AROMATIC) for aa in sequence])
    hbond_prefix = _prefix([float(aa in HBOND) for aa in sequence])
    charge_prefix = _prefix(side_charge)
    x_prefix = _prefix([value * math.cos(index * angle) for index, value in enumerate(hydropathy)])
    y_prefix = _prefix([value * math.sin(index * angle) for index, value in enumerate(hydropathy)])

    def calculate(start: int, size: int) -> dict[str, float]:
        end = start + size
        hydro_sum = hydro_prefix[end] - hydro_prefix[start]
        raw_hydropathy = hydro_sum / size
        aromatic_fraction = (aromatic_prefix[end] - aromatic_prefix[start]) / size
        hbond_fraction = (hbond_prefix[end] - hbond_prefix[start]) / size
        charge = terminal_charge + charge_prefix[end] - charge_prefix[start]
        x = x_prefix[end] - x_prefix[start]
        y = y_prefix[end] - y_prefix[start]
        return {
            "hydrophobicity": clamp((raw_hydropathy + 2.0) / 5.0),
            "aromaticity": clamp(aromatic_fraction / 0.30),
            "positive_charge": clamp(max(charge, 0.0) / max(2.0, size * 0.25)),
            "hbond_potential": clamp(hbond_fraction / 0.65),
            "amphipathicity": clamp((math.sqrt(x * x + y * y) / (size * 4.5)) / 0.65),
            "charge_contrast": clamp(abs(charge) / max(2.0, size * 0.30)),
            "net_charge": charge,
            "raw_hydropathy": raw_hydropathy,
            "aromatic_fraction": aromatic_fraction,
        }

    return calculate


def scan_hotspots(sequence: str, config: dict) -> list[Hotspot]:
    hotspots: list[Hotspot] = []
    ph = float(config["ph"])
    calculate_fast = _standard_window_feature_factory(sequence, ph) if set(sequence) <= VALID_AA else None
    candidate_limit = max(24, int(config["top_hotspots_per_protein"]) * 8)
    for requested_size in config["window_sizes"]:
        size = min(int(requested_size), len(sequence))
        if size <= 0:
            continue
        best_for_size: list[tuple[float, int, Hotspot]] = []
        for start in range(0, len(sequence) - size + 1):
            subsequence = sequence[start:start + size]
            features = calculate_fast(start, size) if calculate_fast else window_features(subsequence, ph)
            hotspot = Hotspot(
                start=start + 1,
                end=start + size,
                sequence=subsequence,
                window_size=size,
                score=_score_window(features, config["window_weights"]),
                features=features,
            )
            entry = (hotspot.score, -start, hotspot)
            if len(best_for_size) < candidate_limit:
                heapq.heappush(best_for_size, entry)
            elif entry[:2] > best_for_size[0][:2]:
                heapq.heapreplace(best_for_size, entry)
        hotspots.extend(entry[2] for entry in best_for_size)
    hotspots.sort(key=lambda item: (-item.score, item.start, item.window_size))
    deduplicated: list[Hotspot] = []
    for hotspot in hotspots:
        overlaps = any(
            max(hotspot.start, kept.start) <= min(hotspot.end, kept.end)
            and (min(hotspot.end, kept.end) - max(hotspot.start, kept.start) + 1)
            / min(hotspot.window_size, kept.window_size) >= 0.80
            for kept in deduplicated
        )
        if not overlaps:
            deduplicated.append(hotspot)
        if len(deduplicated) >= int(config["top_hotspots_per_protein"]):
            break
    return deduplicated or hotspots[:1]


def _reasons(features: dict[str, float], hotspots: list[Hotspot]) -> list[str]:
    best = hotspots[0]
    reasons: list[str] = []
    if best.features["aromaticity"] >= 0.60:
        reasons.append("局部芳香族残基富集")
    if best.features["hydrophobicity"] >= 0.55:
        reasons.append("存在局部疏水斑块")
    if best.features["positive_charge"] >= 0.45:
        reasons.append("热点具有局部正电特征")
    if best.features["amphipathicity"] >= 0.45:
        reasons.append("热点呈两亲性倾向")
    if features["cysteine_fraction"] >= 0.08:
        reasons.append("半胱氨酸富集，可能影响结构稳定性")
    return reasons[:4] or ["由多个中等强度机制特征共同驱动"]


def _warnings(sequence: str, features: dict[str, float]) -> list[str]:
    warnings = ["未用本项目真实实验校准；分数仅用于候选排序", "Binding 排名不能解释为 Removal 潜力"]
    if features["ambiguous_fraction"] > 0:
        warnings.append("序列含非标准或不确定残基")
    if features["transmembrane_like"]:
        warnings.append("含疑似跨膜疏水片段，可能难以表达并造成假阳性")
    if features["aggregation_prone"]:
        warnings.append("存在自身聚集/低溶解性风险")
    if features["low_complexity"]:
        warnings.append("序列复杂度较低，热点解释可能不稳定")
    if len(sequence) < 31:
        warnings.append("序列较短，无法完成全部窗口尺度扫描")
    return warnings


def score_protein(record: ProteinRecord, config: dict) -> RankedProtein:
    sequence = record.scored_sequence
    features = global_features(sequence, float(config["ph"]))
    hotspots = scan_hotspots(sequence, config)
    hotspot_scores = [hotspot.score / 100.0 for hotspot in hotspots]
    best_positive_patch = max(hotspot.features["positive_charge"] for hotspot in hotspots)
    normalized_global = {
        "hotspot_max": hotspot_scores[0],
        "hotspot_top3_mean": mean(hotspot_scores[:3]),
        "global_hydrophobicity": clamp((features["mean_hydropathy"] + 2.0) / 5.0),
        "global_aromaticity": clamp(features["aromatic_fraction"] / 0.20),
        "best_positive_patch": best_positive_patch,
        "global_hbond_potential": clamp(features["hbond_fraction"] / 0.65),
    }
    raw = sum(normalized_global[name] * weight for name, weight in config["protein_weights"].items())
    penalties = config["risk_penalties"]
    raw -= features["transmembrane_like"] * penalties["transmembrane_like"]
    raw -= features["low_complexity"] * penalties["low_complexity"]
    raw -= features["aggregation_prone"] * penalties["aggregation_prone"]
    raw -= clamp(features["ambiguous_fraction"] / 0.10) * penalties["ambiguous_residues"]
    score = 100.0 * clamp(raw)

    confidence = "Medium"
    if (
        features["ambiguous_fraction"] > 0
        or len(sequence) < 15
        or features["transmembrane_like"]
        or features["low_complexity"]
    ):
        confidence = "Low"

    return RankedProtein(
        record=record,
        score=score,
        confidence=confidence,
        features=features,
        hotspots=hotspots,
        reasons=_reasons(features, hotspots),
        warnings=_warnings(sequence, features),
        metadata={"normalized_components": normalized_global},
    )


def rank_proteins(records: list[ProteinRecord], config: dict) -> list[RankedProtein]:
    ranked = [score_protein(record, config) for record in records]
    ranked.sort(key=lambda item: (-item.score, item.record.protein_id))
    count = len(ranked)
    high_count = max(1, round(count * float(config["rank_quantiles"]["high"])))
    low_count = max(1, round(count * float(config["rank_quantiles"]["low"])))
    if count >= 3 and high_count + low_count >= count:
        low_count = max(1, count - high_count - 1)
    high_threshold = ranked[high_count - 1].score
    low_threshold = ranked[count - low_count].score
    for index, item in enumerate(ranked, start=1):
        item.rank = index
        item.percentile = 100.0 * (count - index + 1) / count
        # Keep identical scores in the same tier even when a tie crosses the
        # nominal quantile boundary.
        if item.score >= high_threshold:
            item.binding_rank = "High"
        elif item.score <= low_threshold:
            item.binding_rank = "Low"
        else:
            item.binding_rank = "Medium"
    return ranked


def select_experimental_panel(ranked: list[RankedProtein], size: int = 8) -> list[RankedProtein]:
    if not ranked:
        return []
    target_size = min(size, len(ranked))
    high_n = min(4, max(1, target_size // 2))
    low_n = min(2, max(0, target_size - high_n))
    middle_n = target_size - high_n - low_n

    def feasibility(item: RankedProtein) -> float:
        return item.record.feasibility if item.record.feasibility is not None else 0.5

    high_pool = [item for item in ranked if item.binding_rank == "High"] or ranked
    selected_high = sorted(
        high_pool,
        key=lambda item: (item.confidence != "Medium", -feasibility(item), item.rank),
    )[:high_n]
    selected_ids = {item.record.protein_id for item in selected_high}
    for item in selected_high:
        item.panel_role = "High-priority candidate"

    middle_pool = [item for item in ranked if item.binding_rank == "Medium" and item.record.protein_id not in selected_ids]
    selected_middle: list[RankedProtein] = []
    if middle_n and middle_pool:
        evenly_spaced = [round((index + 1) * (len(middle_pool) + 1) / (middle_n + 1)) - 1 for index in range(middle_n)]
        for position in evenly_spaced:
            candidate = middle_pool[max(0, min(len(middle_pool) - 1, position))]
            if candidate not in selected_middle:
                selected_middle.append(candidate)
        for candidate in middle_pool:
            if len(selected_middle) >= middle_n:
                break
            if candidate not in selected_middle:
                selected_middle.append(candidate)
    for item in selected_middle:
        item.panel_role = "Middle-range comparator"
        selected_ids.add(item.record.protein_id)

    reference_lengths = [item.features["length"] for item in selected_high] or [ranked[0].features["length"]]
    target_length = mean(reference_lengths)
    low_pool = [item for item in ranked if item.binding_rank == "Low" and item.record.protein_id not in selected_ids]
    low_pool.sort(
        key=lambda item: (
            item.confidence != "Medium",
            abs(item.features["length"] - target_length),
            -feasibility(item),
            item.rank,
        )
    )
    selected_low = low_pool[:low_n]
    for item in selected_low:
        item.panel_role = "Length-matched low-rank control"
        selected_ids.add(item.record.protein_id)

    panel = selected_high + selected_middle + selected_low
    if len(panel) < target_size:
        for item in ranked:
            if item.record.protein_id not in selected_ids:
                item.panel_role = "Additional comparator"
                panel.append(item)
                selected_ids.add(item.record.protein_id)
            if len(panel) == target_size:
                break
    return panel
