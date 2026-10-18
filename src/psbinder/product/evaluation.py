"""Fixed-budget validation on supplied observed outcomes; no threshold fitting."""
from __future__ import annotations

import hashlib
import json
from statistics import mean

from .core import Request, recommend, resource


def evaluate_panel(panel: dict) -> dict:
    if not isinstance(panel, dict) or not isinstance(panel.get("cases"), list) or not panel["cases"]:
        raise ValueError("验证面板需要非空 cases")
    protocol = panel.get("protocol", {})
    for key in ("endpoint", "readout", "positive_definition", "frozen_before_outcomes", "material_only_order"):
        if not protocol.get(key):
            raise ValueError("验证协议缺少 " + key)
    if protocol["endpoint"] != "direct_adsorption" or protocol["frozen_before_outcomes"] is not True:
        raise ValueError("验证需冻结直接吸附端点和阳性定义")
    baseline_order = protocol["material_only_order"]
    if not isinstance(baseline_order, list) or len(set(baseline_order)) != len(baseline_order):
        raise ValueError("固定材料基线顺序需为唯一材料列表")
    bank = resource("evidence.json")
    outcomes, study_ids, sequences, panel_materials = [], set(), set(), set()
    seen_ids = set()
    for case in panel["cases"]:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str) or case["id"] in seen_ids:
            raise ValueError("验证 case ID 需为唯一文本")
        seen_ids.add(case["id"])
        if not isinstance(case.get("study_id"), str) or not case["study_id"]:
            raise ValueError("每个验证记录需注明独立研究/实验批次")
        request = Request.from_dict(case["request"])
        labels = case.get("observed", {})
        if not isinstance(labels, dict) or set(labels) != set(request.materials):
            raise ValueError("同一面板所有候选材料需有观测结果，不能只验证推荐项")
        if any(type(value) is not bool for value in labels.values()):
            raise ValueError("observed 需为按冻结读数定义的真实布尔结果；null 不是阴性")
        if set(request.materials) - set(baseline_order):
            raise ValueError("固定材料基线必须覆盖所有候选材料")
        if any(option.get("available") is False for option in request.material_options.values()):
            raise ValueError("验证面板的候选材料必须全部可测试")
        budget = min(request.max_tests, len(request.materials))
        # Exclude the evaluated study and identical sequence evidence. Remote homology
        # is deliberately not claimed by this exact-only guard.
        withheld = {"version": bank["version"], "records": [r for r in bank["records"]
                    if r["study_id"] != case["study_id"] and r["sequence"] != request.sequence]}
        prediction = recommend(case["request"], evidence=withheld)
        selected = prediction["selected_materials"]
        material_baseline = [m for m in baseline_order if m in labels][:budget]
        # Frozen simple baseline uses only composition rules, ignoring retrieval and cost.
        simple_request = dict(case["request"], preference="evidence_first", material_options={})
        simple = recommend(simple_request, evidence={"version": "empty", "records": []})["selected_materials"]
        def precision(chosen: list[str]) -> float:
            # Empty/short recommendations do not get free credit: denominator is budget.
            return sum(labels[m] for m in chosen) / budget
        outcomes.append({"case_id": case["id"], "study_id": case["study_id"], "selected": selected,
                         "budget": budget, "filled_slots": len(selected), "product_hits_per_budget": precision(selected),
                         "simple_sequence_hits_per_budget": precision(simple),
                         "material_only_hits_per_budget": precision(material_baseline),
                         "random_expected_hits_per_budget": sum(labels.values()) / len(labels),
                         "withheld_same_study_and_exact_sequence": True})
        study_ids.add(case["study_id"])
        sequences.add(request.sequence)
        panel_materials.update(request.materials)
    study_means = {study: mean(r["product_hits_per_budget"] for r in outcomes if r["study_id"] == study)
                   for study in sorted(study_ids)}
    return {"protocol": protocol, "cases": outcomes, "n_proteins": len(sequences), "n_materials": len(panel_materials),
            "n_studies": len(study_ids), "study_mean_product_hits_per_budget": study_means,
            "means": {key: mean(r[key] for r in outcomes) for key in (
                "product_hits_per_budget", "simple_sequence_hits_per_budget", "material_only_hits_per_budget", "random_expected_hits_per_budget")},
            "panel_sha256": hashlib.sha256(json.dumps(panel, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest(),
            "validation_claim": "descriptive_fixed_panel_comparison_only",
            "release_gate_passed": False,
            "remaining_gates": ["来源和阳性读数独立核验", "多蛋白、多材料、独立研究及样本量充分性", "同源分组隔离核验", "预先冻结的不确定性与客户收益验收"]}
