"""Ranking and filtering logic across single or multiple peptide capability endpoints."""
from __future__ import annotations

from typing import Any


def _endpoint_rank_percentiles(
    rows: list[dict[str, Any]],
    endpoint_key: str,
    direction: str,
) -> dict[int, float]:
    """Map row index -> normalized percentile score in [0, 100] (100 = most favorable)."""
    scored = [
        (idx, row["scores"][endpoint_key]["value"])
        for idx, row in enumerate(rows)
        if endpoint_key in row["scores"] and row["scores"][endpoint_key]["value"] is not None
    ]
    if not scored:
        return {}
    if len(scored) == 1:
        return {scored[0][0]: 100.0}

    reverse = direction == "desc"
    scored.sort(key=lambda item: (-item[1] if reverse else item[1], item[0]))

    # Assign average rank on exact ties so equal scores get equal percentiles.
    n = len(scored)
    result: dict[int, float] = {}
    i = 0
    while i < n:
        j = i + 1
        while j < n and scored[j][1] == scored[i][1]:
            j += 1
        avg_pos = (i + j - 1) / 2.0
        pct = 100.0 * (1.0 - avg_pos / (n - 1))
        for k in range(i, j):
            result[scored[k][0]] = pct
        i = j
    return result


def _seed_endpoint_percentile(
    rows: list[dict[str, Any]],
    endpoint_key: str,
    direction: str,
    seed_val: float,
) -> float | None:
    vals = [
        row["scores"][endpoint_key]["value"]
        for row in rows
        if endpoint_key in row["scores"] and row["scores"][endpoint_key]["value"] is not None
    ]
    if not vals:
        return None
    if len(vals) == 1:
        v = vals[0]
        if seed_val == v:
            return 50.0
        better = seed_val > v if direction == "desc" else seed_val < v
        return 100.0 if better else 0.0
    better_than = sum(1 for v in vals if (seed_val > v if direction == "desc" else seed_val < v))
    equal_to = sum(1 for v in vals if seed_val == v)
    return 100.0 * (better_than + 0.5 * equal_to) / len(vals)


def rank_results(
    rows: list[dict[str, Any]],
    endpoint_columns: list[dict[str, Any]],
    *,
    sort_by: str | None = None,
    sort_order: str | None = None,
    applicable_only: bool = False,
    exclude_cp: bool = False,
    improved_only: bool = False,
    edit_kind: str = "",
    seed_scores: dict[str, Any] | None = None,
    search: str = "",
) -> dict[str, Any]:
    """Rank scored peptide records by one endpoint or multi-direction average percentile."""
    ep_map = {ep["key"]: ep for ep in endpoint_columns}
    if not endpoint_columns:
        raise ValueError("没有可排序的能力端点")

    if not sort_by or (sort_by != "composite" and sort_by not in ep_map):
        sort_by = endpoint_columns[0]["key"] if len(endpoint_columns) == 1 else "composite"

    if sort_by == "composite":
        pct_tables = {
            ep["key"]: _endpoint_rank_percentiles(rows, ep["key"], ep["direction"])
            for ep in endpoint_columns
        }
        active_order = sort_order or "desc"
    else:
        ep = ep_map[sort_by]
        active_order = sort_order or ep["direction"]
        pct_tables = {}

    seed_composite_score: float | None = None
    if seed_scores and sort_by == "composite":
        seed_pcts = []
        for ep in endpoint_columns:
            sc = seed_scores.get(ep["key"])
            if sc and sc.get("value") is not None:
                pct = _seed_endpoint_percentile(rows, ep["key"], ep["direction"], float(sc["value"]))
                if pct is not None:
                    seed_pcts.append(pct)
        if seed_pcts:
            seed_composite_score = sum(seed_pcts) / len(seed_pcts)

    enriched: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        copy = {**row}
        if sort_by == "composite":
            available_pcts = [pct_tables[ep["key"]][idx] for ep in endpoint_columns if idx in pct_tables[ep["key"]]]
            all_ready = len(available_pcts) == len(endpoint_columns)
            copy["composite_score"] = (
                sum(available_pcts) / len(available_pcts) if available_pcts else None
            )
            copy["composite_coverage"] = len(available_pcts)
            copy["sort_applicable"] = all_ready
            copy["sort_partial_ready"] = bool(available_pcts)
        else:
            cell = row["scores"].get(sort_by)
            copy["composite_score"] = None
            copy["composite_coverage"] = 1 if (cell and cell["value"] is not None) else 0
            copy["sort_applicable"] = bool(cell and cell["value"] is not None)
            copy["sort_partial_ready"] = copy["sort_applicable"]

        if seed_scores:
            deltas: dict[str, dict[str, float]] = {}
            for ep in endpoint_columns:
                k = ep["key"]
                c_val = row["scores"].get(k, {}).get("value")
                s_val = seed_scores.get(k, {}).get("value")
                if c_val is not None and s_val is not None:
                    raw_d = float(c_val) - float(s_val)
                    fav_d = raw_d if ep["direction"] == "desc" else -raw_d
                    deltas[k] = {"delta": raw_d, "favorable_delta": fav_d}
            copy["deltas"] = deltas
            if sort_by == "composite":
                if copy["composite_score"] is not None and seed_composite_score is not None:
                    copy["improved"] = copy["composite_score"] > seed_composite_score + 1e-6
                elif copy["composite_score"] is not None and seed_composite_score is None:
                    copy["improved"] = True
                else:
                    copy["improved"] = False
            else:
                d_info = deltas.get(sort_by)
                if d_info is not None:
                    copy["improved"] = d_info["favorable_delta"] > 1e-6
                elif copy["sort_applicable"] and seed_scores.get(sort_by, {}).get("value") is None:
                    copy["improved"] = True
                else:
                    copy["improved"] = False

        enriched.append(copy)

    def sort_key(item: dict[str, Any]) -> tuple:
        if sort_by == "composite":
            # Full-coverage sequences rank first, partial coverage next, inapplicable last.
            score = item["composite_score"]
            tier = 0 if item["sort_applicable"] else (1 if item["sort_partial_ready"] else 2)
            val = (-score if active_order == "desc" else score) if score is not None else 0.0
            return (tier, -item["composite_coverage"], val, item["sequence"], item["original_row"])

        cell = item["scores"].get(sort_by)
        val = cell["value"] if cell else None
        if val is None:
            return (1, 0.0, item["sequence"], item["original_row"])
        directed = -val if active_order == "desc" else val
        return (0, directed, item["sequence"], item["original_row"])

    enriched.sort(key=sort_key)

    rank_num = 1
    for item in enriched:
        if item["sort_applicable"] or (sort_by == "composite" and item["sort_partial_ready"]):
            item["rank"] = rank_num
            rank_num += 1
        else:
            item["rank"] = None

    needle = search.strip().upper()
    filtered: list[dict[str, Any]] = []
    for item in enriched:
        if applicable_only and not item["sort_applicable"]:
            continue
        if exclude_cp and item["contains_cp"]:
            continue
        if improved_only and not item.get("improved"):
            continue
        if edit_kind and item.get("edit_kind") != edit_kind:
            continue
        if needle:
            haystack = f"{item['display_id']} {item['sequence']} {item.get('edit_label', '')}".upper()
            if needle not in haystack:
                continue
        filtered.append(item)

    return {
        "sort_by": sort_by,
        "sort_order": active_order,
        "total_count": len(enriched),
        "filtered_count": len(filtered),
        "applicable_count": sum(1 for r in enriched if r["sort_applicable"]),
        "improved_count": sum(1 for r in enriched if r.get("improved")),
        "seed_composite_score": seed_composite_score,
        "rows": filtered,
    }
