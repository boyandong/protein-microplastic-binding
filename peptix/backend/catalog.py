"""Read-only catalog metadata for Peptix's 13 equal peptide directions and sample sets."""
from __future__ import annotations

import csv
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import yaml

from . import AI_MOLINGA_ROOT, PEPTIX_ROOT, PLATFORM_ROOT

ACTIVE_ORDER = [
    "F01", "F02", "F03", "F04",
    "F09", "F10", "F12", "F15",
    "F19", "F21", "F23", "F24",
    "S01",
]

MODULE_UI_META: dict[str, dict[str, Any]] = {
    "F01": {
        "title": "抗细菌",
        "title_en": "Antibacterial",
        "group": "抗感染",
        "group_en": "Anti-infective",
        "accent": "blue",
        "summary": "抗菌肽活性二分类倾向",
        "summary_en": "Binary antibacterial peptide activity tendency",
        "note": "基于 UniDL4BioPep 抗菌数据集训练，未提供特定菌株 MIC 浓度。",
        "note_en": "Trained on UniDL4BioPep antibacterial benchmark; does not predict strain-specific MIC.",
        "default_direction": "desc",
        "direction_label": "越高越强",
        "direction_label_en": "Higher = Stronger",
    },
    "F02": {
        "title": "抗真菌",
        "title_en": "Antifungal",
        "group": "抗感染",
        "group_en": "Anti-infective",
        "accent": "blue",
        "summary": "抗真菌肽活性分类倾向",
        "summary_en": "Binary antifungal peptide activity tendency",
        "note": "基于 UniDL4BioPep 抗真菌基准训练，未校准为绝对抑菌概率。",
        "note_en": "Trained on UniDL4BioPep antifungal benchmark; uncalibrated classification score.",
        "default_direction": "desc",
        "direction_label": "越高越强",
        "direction_label_en": "Higher = Stronger",
    },
    "F03": {
        "title": "抗病毒",
        "title_en": "Antiviral",
        "group": "抗感染",
        "group_en": "Anti-infective",
        "accent": "blue",
        "summary": "抗病毒肽活性分类倾向",
        "summary_en": "Binary antiviral peptide activity tendency",
        "note": "基于 UniDL4BioPep 抗病毒基准训练，不区分具体病毒株。",
        "note_en": "Trained on UniDL4BioPep antiviral benchmark; not strain-specific.",
        "default_direction": "desc",
        "direction_label": "越高越强",
        "direction_label_en": "Higher = Stronger",
    },
    "F04": {
        "title": "抗寄生虫",
        "title_en": "Antiparasitic",
        "group": "抗感染",
        "group_en": "Anti-infective",
        "accent": "blue",
        "summary": "抗寄生虫肽活性分类倾向",
        "summary_en": "Binary antiparasitic peptide activity tendency",
        "note": "基准测试集共 78 条样本，结果建议作为初筛参考并结合实验核验。",
        "note_en": "Test split has 78 rows; use as an exploratory screen with experimental validation.",
        "default_direction": "desc",
        "direction_label": "越高越强",
        "direction_label_en": "Higher = Stronger",
    },
    "F09": {
        "title": "ACE 抑制",
        "title_en": "ACE Inhibition",
        "group": "酶抑与代谢",
        "group_en": "Enzyme & Metabolic",
        "accent": "indigo",
        "summary": "血管紧张素转化酶抑制倾向",
        "summary_en": "ACE inhibitory peptide classification signal",
        "note": "基于 pLM4ACE 清洗分类集训练，输出分类倾向，非 IC50 实测值。",
        "note_en": "Trained on pLM4ACE cleaned dataset; binary classification signal, not IC50.",
        "default_direction": "desc",
        "direction_label": "越高越强",
        "direction_label_en": "Higher = Stronger",
    },
    "F10": {
        "title": "DPP-IV 抑制",
        "title_en": "DPP-IV Inhibition",
        "group": "酶抑与代谢",
        "group_en": "Enzyme & Metabolic",
        "accent": "indigo",
        "summary": "二肽基肽酶 IV 抑制倾向",
        "summary_en": "DPP-IV inhibitory peptide classification signal",
        "note": "基于 UniDL4BioPep DPP-IV 数据集训练，输出未校准分类分值。",
        "note_en": "Trained on UniDL4BioPep DPP-IV benchmark; uncalibrated classification score.",
        "default_direction": "desc",
        "direction_label": "越高越强",
        "direction_label_en": "Higher = Stronger",
    },
    "F12": {
        "title": "抗癌",
        "title_en": "Anticancer",
        "group": "免疫与细胞",
        "group_en": "Cell & Immune",
        "accent": "teal",
        "summary": "抗癌肽活性分类倾向",
        "summary_en": "Anticancer peptide activity classification signal",
        "note": "基于 UniDL4BioPep ACP 数据集训练，未区分具体癌细胞系。",
        "note_en": "Trained on UniDL4BioPep ACP benchmark; not cell-line specific.",
        "default_direction": "desc",
        "direction_label": "越高越强",
        "direction_label_en": "Higher = Stronger",
    },
    "F15": {
        "title": "抗炎",
        "title_en": "Anti-inflammatory",
        "group": "免疫与细胞",
        "group_en": "Cell & Immune",
        "accent": "teal",
        "summary": "抗炎肽活性分类倾向",
        "summary_en": "Anti-inflammatory peptide activity signal",
        "note": "基于 AIP-MDL 数据集训练，适用长度较窄（11–25 aa）。",
        "note_en": "Trained on AIP-MDL dataset; narrow applicable length window (11–25 aa).",
        "default_direction": "desc",
        "direction_label": "越高越强",
        "direction_label_en": "Higher = Stronger",
    },
    "F19": {
        "title": "抗氧化",
        "title_en": "Antioxidant",
        "group": "功能特性",
        "group_en": "Functional",
        "accent": "teal",
        "summary": "自由基清除与金属螯合双端点",
        "summary_en": "Dual endpoints: free radical scavenging & metal chelation",
        "note": "基于 AnOxPePred p70 训练；其中金属螯合测试集阳性仅 11 条。",
        "note_en": "Trained on AnOxPePred p70; metal chelation test split has 11 positive samples.",
        "default_direction": "desc",
        "direction_label": "越高越强",
        "direction_label_en": "Higher = Stronger",
    },
    "F21": {
        "title": "神经肽",
        "title_en": "Neuropeptide",
        "group": "功能特性",
        "group_en": "Functional",
        "accent": "indigo",
        "summary": "神经肽信号类别倾向",
        "summary_en": "Neuropeptide classification signal",
        "note": "基于 UniDL4BioPep NeuroPred 基准训练，未校准为受体亲和力。",
        "note_en": "Trained on UniDL4BioPep NeuroPred benchmark; uncalibrated score.",
        "default_direction": "desc",
        "direction_label": "越高越强",
        "direction_label_en": "Higher = Stronger",
    },
    "F23": {
        "title": "非污损",
        "title_en": "Non-fouling",
        "group": "界面与材料",
        "group_en": "Interface & Material",
        "accent": "cyan",
        "summary": "抗非特异性吸附 / 防污表面倾向",
        "summary_en": "Anti-biofouling surface peptide signal",
        "note": "基于 PepADMET 非污损数据集，适用于该基准定义下的非污损倾向。",
        "note_en": "Trained on PepADMET non-fouling benchmark under its benchmark definition.",
        "default_direction": "desc",
        "direction_label": "越高越强",
        "direction_label_en": "Higher = Stronger",
    },
    "F24": {
        "title": "微塑料吸附",
        "title_en": "PS Microplastic",
        "group": "界面与材料",
        "group_en": "Interface & Material",
        "accent": "cyan",
        "summary": "聚苯乙烯（PS）PepBD 模拟排序",
        "summary_en": "Polystyrene (PS) PepBD simulation proxy ranking",
        "note": "仅支持恰好 12 aa 且不含 C/P 的序列；分值越低越有利，非实测吸附量。",
        "note_en": "Requires exact 12 aa without C/P; lower score is more favorable within PS (simulation proxy).",
        "default_direction": "asc",
        "direction_label": "越低越有利",
        "direction_label_en": "Lower = Better",
    },
    "S01": {
        "title": "溶血风险",
        "title_en": "Hemolysis Risk",
        "group": "安全筛查",
        "group_en": "Safety Screen",
        "accent": "amber",
        "summary": "红细胞溶血风险初筛信号",
        "summary_en": "Hemolytic risk screening signal",
        "note": "基于 HemoPI2 二分类数据集；分值越低代表溶血倾向越低。",
        "note_en": "Trained on HemoPI2 binary dataset; lower scores indicate lower predicted hemolytic risk.",
        "default_direction": "asc",
        "direction_label": "越低越安全",
        "direction_label_en": "Lower = Safer",
    },
}

ENDPOINT_LABELS = {
    "antibacterial_activity": "抗细菌信号",
    "antifungal_activity": "抗真菌信号",
    "antiviral_activity": "抗病毒信号",
    "antiparasitic_activity": "抗寄生虫信号",
    "ace_inhibitory_activity": "ACE 抑制信号",
    "dppiv_inhibitory_activity": "DPP-IV 抑制信号",
    "anticancer_activity": "抗癌信号",
    "antiinflammatory_activity": "抗炎信号",
    "free_radical_scavenging_class": "自由基清除",
    "metal_chelation_class": "金属螯合",
    "neuropeptide_class": "神经肽信号",
    "nonfouling_activity": "非污损信号",
    "adsorption_simulation_score": "PS 模拟代理分值",
    "hemolytic_activity": "溶血风险信号",
}

ENDPOINT_LABELS_EN = {
    "antibacterial_activity": "Antibacterial",
    "antifungal_activity": "Antifungal",
    "antiviral_activity": "Antiviral",
    "antiparasitic_activity": "Antiparasitic",
    "ace_inhibitory_activity": "ACE Inhibition",
    "dppiv_inhibitory_activity": "DPP-IV Inhibition",
    "anticancer_activity": "Anticancer",
    "antiinflammatory_activity": "Anti-inflammatory",
    "free_radical_scavenging_class": "Radical Scavenging",
    "metal_chelation_class": "Metal Chelation",
    "neuropeptide_class": "Neuropeptide",
    "nonfouling_activity": "Non-fouling",
    "adsorption_simulation_score": "PS Simulation Proxy",
    "hemolytic_activity": "Hemolysis Risk",
}

INACTIVE_TITLE_MAP = {
    "F05": "抗生物膜",
    "F06": "抗菌协同",
    "F07": "内毒素中和",
    "F08": "肽-蛋白结合",
    "F11": "其他酶抑制",
    "F13": "MHC-I 结合",
    "F14": "MHC-II 结合",
    "F16": "抗过敏",
    "F17": "细胞穿透",
    "F18": "血脑屏障穿透",
    "F20": "抗衰老",
    "F22": "群体感应调节",
    "S02": "哺乳动物细胞毒性",
    "S03": "神经毒性风险",
    "S04": "致敏性",
    "S05": "一般毒性",
}

SAMPLES: dict[str, dict[str, Any]] = {
    "f01_top30": {
        "id": "f01_top30",
        "name": "示例：抗菌高分肽段 (30 条)",
        "name_en": "Sample: Antibacterial Top 30",
        "description": "长度 7–19 aa，含基因/蛋白编号",
        "description_en": "7–19 aa peptides with gene/protein IDs",
        "path": AI_MOLINGA_ROOT / "F01-antibacterial-Top30.csv",
        "sequence_col": "sequence",
        "id_col": "genes",
    },
    "aocc_ps_top30": {
        "id": "aocc_ps_top30",
        "name": "示例：12 肽窗口序列 (30 条)",
        "name_en": "Sample: 12-mer Windows (30)",
        "description": "标准 12 aa 窗口序列（部分含 C/P，可同时测试 F24 与其他方向）",
        "description_en": "Canonical 12-mers (some with C/P, testable across F24 & others)",
        "path": AI_MOLINGA_ROOT / "output" / "aocc_v1_ps" / "run01" / "peptides_top30.csv",
        "sequence_col": "sequence",
        "id_col": "source_ids_or_id_position",
    },
    "ps_12mer_panel": {
        "id": "ps_12mer_panel",
        "name": "示例：无 C/P 12 肽探索面板 (8 条)",
        "name_en": "Sample: C/P-free 12-mers (8)",
        "description": "全部满足 12 aa 且无 C/P，13 个方向中的多数方向均可同时评分",
        "description_en": "All 12 aa without C/P, suitable for joint scoring across directions",
        "path": PEPTIX_ROOT / "samples" / "ps_12mer_panel.csv",
        "sequence_col": "sequence",
        "id_col": "slot",
    },
}


@lru_cache(maxsize=1)
def load_registries() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the immutable YAML registries from peptide-platform-phase1."""
    modules = yaml.safe_load((PLATFORM_ROOT / "module_registry.yaml").read_text(encoding="utf-8"))["modules"]
    models = yaml.safe_load((PLATFORM_ROOT / "model_registry.yaml").read_text(encoding="utf-8"))["models"]
    classifiers = {item["module_id"]: item for item in models if item.get("local_research_route")}
    return modules, classifiers


@lru_cache(maxsize=16)
def load_report(report_rel: str) -> dict[str, Any]:
    """Read a trained module's report JSON."""
    return json.loads((PLATFORM_ROOT / report_rel).read_text(encoding="utf-8"))


def training_length_for(module_id: str, report: dict[str, Any]) -> list[int]:
    """Return [min_len, max_len] for a classifier module."""
    if module_id == "F19":
        ingestion = json.loads(
            (PLATFORM_ROOT / "datasets" / "anoxpepred_p70" / "ingestion_report.json").read_text(encoding="utf-8")
        )
        return [int(x) for x in ingestion["training_length"]]
    return [int(x) for x in report["training_length"]]


def build_catalog() -> dict[str, Any]:
    """Build the unified frontend catalog containing 13 equal active directions and planned inventory."""
    modules, classifiers = load_registries()
    active_directions: list[dict[str, Any]] = []

    for mid in ACTIVE_ORDER:
        cfg = modules[mid]
        ui = MODULE_UI_META[mid]
        if mid == "F24":
            endpoints = [
                {
                    "key": "F24:adsorption_simulation_score",
                    "endpoint": "adsorption_simulation_score",
                    "label": ENDPOINT_LABELS["adsorption_simulation_score"],
                    "label_en": ENDPOINT_LABELS_EN["adsorption_simulation_score"],
                    "direction": "asc",
                    "direction_label": ui["direction_label"],
                    "direction_label_en": ui["direction_label_en"],
                    "auroc": None,
                    "test_n": None,
                    "positives": None,
                    "value_type": "simulation_proxy",
                }
            ]
            active_directions.append(
                {
                    "id": mid,
                    "title": ui["title"],
                    "title_en": ui["title_en"],
                    "name_en": cfg["name"],
                    "group": ui["group"],
                    "group_en": ui["group_en"],
                    "accent": ui["accent"],
                    "summary": ui["summary"],
                    "summary_en": ui["summary_en"],
                    "note": ui["note"],
                    "note_en": ui["note_en"],
                    "model_id": "ESM-MATERIAL-MAIN-100K-V1",
                    "target": "PS",
                    "training_length": [12, 12],
                    "excluded_residues": ["C", "P"],
                    "default_direction": ui["default_direction"],
                    "direction_label": ui["direction_label"],
                    "direction_label_en": ui["direction_label_en"],
                    "source": "PepBD (PS)",
                    "endpoints": endpoints,
                }
            )
            continue

        model = classifiers[mid]
        report = load_report(model["report"])
        endpoints = []
        for ep_name, ep_data in report["endpoints"].items():
            stats = ep_data["all_test"]
            endpoints.append(
                {
                    "key": f"{mid}:{ep_name}",
                    "endpoint": ep_name,
                    "label": ENDPOINT_LABELS.get(ep_name, ep_name),
                    "label_en": ENDPOINT_LABELS_EN.get(ep_name, ep_name),
                    "direction": ui["default_direction"],
                    "direction_label": ui["direction_label"],
                    "direction_label_en": ui["direction_label_en"],
                    "auroc": round(float(stats["auroc"]), 4),
                    "average_precision": round(float(stats["average_precision"]), 4),
                    "test_n": int(stats["n"]),
                    "positives": int(stats["positives"]),
                    "value_type": "uncalibrated_classifier_score",
                }
            )
        active_directions.append(
            {
                "id": mid,
                "title": ui["title"],
                "title_en": ui["title_en"],
                "name_en": cfg["name"],
                "group": ui["group"],
                "group_en": ui["group_en"],
                "accent": ui["accent"],
                "summary": ui["summary"],
                "summary_en": ui["summary_en"],
                "note": ui["note"],
                "note_en": ui["note_en"],
                "model_id": model["model_id"],
                "target": model.get("target"),
                "training_length": training_length_for(mid, report),
                "excluded_residues": [],
                "default_direction": ui["default_direction"],
                "direction_label": ui["direction_label"],
                "direction_label_en": ui["direction_label_en"],
                "source": report.get("source", ""),
                "endpoints": endpoints,
            }
        )

    planned = []
    for mid, cfg in modules.items():
        if mid in ACTIVE_ORDER:
            continue
        planned.append(
            {
                "id": mid,
                "title": INACTIVE_TITLE_MAP.get(mid, cfg["name"]),
                "name_en": cfg["name"],
                "model_status": cfg["model_status"],
                "data_status": cfg["data_status"],
            }
        )

    sample_list = [
        {
            "id": s["id"],
            "name": s["name"],
            "name_en": s["name_en"],
            "description": s["description"],
            "description_en": s["description_en"],
            "available": s["path"].exists(),
        }
        for s in SAMPLES.values()
    ]

    return {
        "app_name": "Peptix",
        "active_count": len(active_directions),
        "total_catalog_count": len(modules),
        "directions": active_directions,
        "planned_directions": planned,
        "samples": sample_list,
    }


def read_sample_rows(sample_id: str) -> tuple[str, list[str], list[dict[str, Any]], str, str]:
    """Load a built-in sample CSV as structured rows for immediate preview/scoring."""
    if sample_id not in SAMPLES:
        raise ValueError("未知示例数据集")
    spec = SAMPLES[sample_id]
    path: Path = spec["path"]
    if not path.exists():
        raise FileNotFoundError(f"示例文件不存在：{path.name}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]
    return f"{sample_id}.csv", headers, rows, spec["sequence_col"], spec["id_col"]
