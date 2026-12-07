"""Deterministic customer decisions; no historical priors, training or network calls."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
from importlib.resources import files
import json
import math
import re
from typing import Any
from urllib.parse import urlparse
from pathlib import Path

from psbinder.geometry import APOLAR, AROMATIC, net_charge
from . import PRODUCT_VERSION, RULE_VERSION

AA = set("ACDEFGHIKLMNPQRSTVWY")
GROUPS = {"none", "sulfate", "carboxyl", "amine", "hydroxyl"}
OPTION_KEYS = {"available", "relative_cost", "zeta_mv", "supplier", "diameter_um", "functional_group"}


def resource(name: str) -> dict:
    return json.loads(files(__package__).joinpath("resources", name).read_text(encoding="utf-8"))


def catalog() -> dict:
    return resource("materials.json")


def finite_number(value: Any, name: str, low: float, high: float) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是数字")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} 必须是数字") from exc
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} 必须在 {low:g}–{high:g} 范围内")
    return number


def clean_sequence(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("请提供实际蛋白序列")
    lines = value.strip().splitlines()
    if any(line.startswith(">") for line in lines):
        if not lines[0].startswith(">") or sum(line.startswith(">") for line in lines) != 1:
            raise ValueError("每次请求仅接受一条 FASTA 序列")
        lines = lines[1:]
    sequence = re.sub(r"\s+", "", "".join(lines))
    if sequence and not sequence.isascii():
        raise ValueError("序列仅接受 ASCII 氨基酸字母")
    sequence = sequence.upper()
    if sequence.endswith("*"):
        sequence = sequence[:-1]
    if not 5 <= len(sequence) <= 10000:
        raise ValueError("序列长度需在 5–10000 个残基之间")
    invalid = sorted(set(sequence) - AA)
    if invalid:
        raise ValueError("请解析非标准或未知残基后再提交：" + ", ".join(invalid))
    return sequence


@dataclass
class Request:
    sequence: str
    protein_name: str = "输入蛋白"
    materials: list[str] = field(default_factory=lambda: ["PS", "PE", "PET", "PMMA"])
    diameter_um: float = 1.0
    functional_group: str = "none"
    ph: float | None = None
    ionic_strength_m: float | None = None
    temperature_c: float | None = None
    buffer: str = ""
    protein_concentration_mg_ml: float | None = None
    plastic_concentration_mg_ml: float | None = None
    incubation_time_h: float | None = None
    max_tests: int = 2
    preference: str = "evidence_first"
    material_options: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict) -> "Request":
        if not isinstance(payload, dict):
            raise ValueError("请求必须是 JSON 对象")
        unexpected = set(payload) - set(cls.__dataclass_fields__)
        if unexpected:
            raise ValueError("未知字段：" + ", ".join(sorted(unexpected)))
        data = dict(payload)
        data["sequence"] = clean_sequence(data.get("sequence"))
        for name, limit in (("protein_name", 160), ("buffer", 500)):
            if name in data and (not isinstance(data[name], str) or len(data[name]) > limit):
                raise ValueError(f"{name} 必须是长度不超过 {limit} 的文本")
        materials = data.get("materials", ["PS", "PE", "PET", "PMMA"])
        valid = {m["id"] for m in catalog()["materials"]}
        if not isinstance(materials, list) or not materials or any(not isinstance(m, str) for m in materials):
            raise ValueError("请选择至少一种材料")
        materials = [m.upper() for m in materials]
        if len(set(materials)) != len(materials) or set(materials) - valid:
            raise ValueError("材料必须唯一且来自材料库：" + ", ".join(sorted(valid)))
        data["materials"] = materials
        ranges = {"diameter_um": (0.001, 5000), "ph": (0, 14), "ionic_strength_m": (0, 5),
                  "temperature_c": (0, 100), "protein_concentration_mg_ml": (0.000001, 1000),
                  "plastic_concentration_mg_ml": (0.000001, 1000), "incubation_time_h": (0.000001, 10000)}
        for name, (low, high) in ranges.items():
            if name in data:
                data[name] = finite_number(data[name], name, low, high)
        if data.get("diameter_um", 1) is None:
            raise ValueError("请提供粒径（μm）")
        if not isinstance(data.get("functional_group", "none"), str) or data.get("functional_group", "none") not in GROUPS:
            raise ValueError("不支持的表面修饰")
        maximum = data.get("max_tests", 2)
        if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 7:
            raise ValueError("测试组合数需为 1–7 的整数")
        if not isinstance(data.get("preference", "evidence_first"), str) or data.get("preference", "evidence_first") not in {"evidence_first", "lower_cost"}:
            raise ValueError("不支持的客户偏好")
        options = data.get("material_options", {})
        if not isinstance(options, dict) or set(options) - set(materials):
            raise ValueError("材料选项必须对应本次候选材料")
        validated = {}
        for material, option in options.items():
            if not isinstance(option, dict) or set(option) - OPTION_KEYS:
                raise ValueError(f"{material} 的材料选项无效")
            option = dict(option)
            if "available" in option and not isinstance(option["available"], bool):
                raise ValueError("available 必须是布尔值")
            for key, bounds in {"relative_cost": (0, 1e9), "zeta_mv": (-200, 200), "diameter_um": (0.001, 5000)}.items():
                if key in option:
                    option[key] = finite_number(option[key], key, *bounds)
            if "functional_group" in option and (not isinstance(option["functional_group"], str) or option["functional_group"] not in GROUPS):
                raise ValueError("不支持的表面修饰")
            if "supplier" in option and (not isinstance(option["supplier"], str) or len(option["supplier"]) > 300):
                raise ValueError("supplier 必须是长度不超过 300 的文本")
            validated[material] = option
        data["material_options"] = validated
        return cls(**data)


def validate_sources(payload: dict) -> dict:
    if not isinstance(payload, dict) or not isinstance(payload.get("sources"), list):
        raise ValueError("来源库需包含 sources 列表")
    sources = {}
    for source in payload["sources"]:
        if not isinstance(source, dict) or any(
            not isinstance(source.get(key), str) or not source[key].strip() for key in ("id", "title", "url")
        ):
            raise ValueError("来源需包含非空的 id、title 和 url")
        identifier = source["id"]
        if identifier in sources:
            raise ValueError("来源 ID 重复")
        url = urlparse(source["url"])
        if url.scheme != "https" or not url.hostname or url.username is not None or url.password is not None:
            raise ValueError("来源链接必须为无凭据的 HTTPS 地址")
        sources[identifier] = source
    return sources


def validate_evidence(payload: dict, sources: dict) -> list[dict]:
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError("证据库需包含 records 列表")
    source_ids = validate_sources(sources)
    polymers = {m["id"] for m in catalog()["materials"]}
    seen = set()
    for record in payload["records"]:
        required = {"id", "study_id", "source_id", "review_status", "protein_name", "sequence",
                    "sequence_provenance", "endpoint", "direction", "polymer", "form",
                    "functional_group", "diameter_nm", "conditions", "method", "locator", "limitations"}
        if not isinstance(record, dict) or required - set(record):
            raise ValueError("证据记录缺少必需字段")
        for key in ("id", "study_id", "source_id", "protein_name", "method", "locator"):
            if not isinstance(record[key], str) or not record[key].strip():
                raise ValueError(f"证据 {key} 需为非空文本")
        if record["id"] in seen:
            raise ValueError("证据 ID 重复")
        seen.add(record["id"])
        if record["source_id"] not in source_ids:
            raise ValueError("证据缺少已登记的来源")
        if record["review_status"] not in ("reviewed", "unreviewed"):
            raise ValueError("无效的核验状态")
        if record["direction"] not in ("supports", "opposes", "mixed"):
            raise ValueError("无效的证据方向")
        if record["sequence_provenance"] not in ("experimental_construct", "reference_sequence_not_experimental_construct", "unknown"):
            raise ValueError("无效的序列来源")
        if record["sequence"] not in (None, ""):
            clean_sequence(record["sequence"])
        if record["endpoint"] not in ("direct_adsorption", "corona_enrichment", "aggregation", "removal", "simulation", "peptide_binding"):
            raise ValueError("未知的测量端点")
        if not isinstance(record["polymer"], str) or record["polymer"] not in polymers:
            raise ValueError("证据聚合物不在材料库中")
        group = record["functional_group"]
        if record["form"] not in ("particle", "film") or not isinstance(group, str) or group not in GROUPS | {"unknown"}:
            raise ValueError("无效的材料状态")
        if record["diameter_nm"] is not None and type(record["diameter_nm"]) not in {int, float}:
            raise ValueError("证据粒径需为数值或 null")
        finite_number(record["diameter_nm"], "diameter_nm", 1, 5e6)
        if not isinstance(record["conditions"], dict) or not isinstance(record["limitations"], list):
            raise ValueError("证据条件及限制的格式无效")
        for name, bounds in {"ph": (0, 14), "ionic_strength_m": (0, 5), "temperature_c": (0, 100),
                             "protein_concentration_mg_ml": (0.000001, 1000), "plastic_concentration_mg_ml": (0.000001, 1000),
                             "incubation_time_h": (0.000001, 10000)}.items():
            value = record["conditions"].get(name)
            if value is not None and type(value) not in {int, float}:
                raise ValueError("证据条件需为数值或 null")
            finite_number(value, name, *bounds)
        if "buffer" in record["conditions"] and not isinstance(record["conditions"]["buffer"], str):
            raise ValueError("证据缓冲液需为文本")
    return payload["records"]


def load_bank(evidence: dict | None = None, sources: dict | None = None) -> tuple[list[dict], dict]:
    sources = resource("sources.json") if sources is None else sources
    evidence = resource("evidence.json") if evidence is None else evidence
    return validate_evidence(evidence, sources), {s["id"]: s for s in sources["sources"]}


def material_profile(request: Request, material: dict) -> dict:
    option = request.material_options.get(material["id"], {})
    return {**material, "form": "particle", "diameter_nm": (option.get("diameter_um") or request.diameter_um) * 1000,
            "functional_group": option.get("functional_group", request.functional_group),
            "zeta_mv": option.get("zeta_mv"), "charge_source": "user_supplied" if option.get("zeta_mv") is not None else "unknown",
            "supplier": option.get("supplier", ""), "available": option.get("available", True),
            "availability_source": "user_supplied" if "available" in option else "candidate_not_confirmed_stock",
            "relative_cost": option.get("relative_cost"), "descriptor_source": "generic_repeat_unit_chemistry_not_measured_surface"}


def match_record(request: Request, profile: dict, record: dict, source: dict) -> dict:
    gaps = []
    exact_sequence = bool(record["sequence"] and clean_sequence(record["sequence"]) == request.sequence)
    if not exact_sequence:
        gaps.append("没有与输入序列相同的蛋白证据")
    if record["sequence_provenance"] != "experimental_construct":
        gaps.append("文献未提供已核对的实际构建序列")
    if record["functional_group"] != profile["functional_group"]:
        gaps.append("表面修饰不同或未知")
    if record["form"] != profile["form"]:
        gaps.append("材料形态不同")
    size = record["diameter_nm"]
    if size is None or max(size, profile["diameter_nm"]) / min(size, profile["diameter_nm"]) > 1.25:
        gaps.append("粒径不同或未报告")
    for name, label in (("ph", "pH"), ("ionic_strength_m", "离子强度"), ("temperature_c", "温度"),
                        ("protein_concentration_mg_ml", "蛋白浓度"), ("plastic_concentration_mg_ml", "颗粒浓度"),
                        ("incubation_time_h", "接触时间")):
        query = getattr(request, name)
        measured = record["conditions"].get(name)
        if query is None or measured is None:
            gaps.append(label + "缺失，不能视为条件一致")
        elif name in {"ph", "temperature_c"}:
            if abs(query - measured) > (0.5 if name == "ph" else 5):
                gaps.append(label + "不匹配")
        elif query == 0 or measured == 0:
            if query != measured:
                gaps.append(label + "不匹配")
        elif max(query, measured) / min(query, measured) > 2:
            gaps.append(label + "不匹配")
    if not request.buffer or not record["conditions"].get("buffer") or request.buffer.casefold() != record["conditions"]["buffer"].casefold():
        gaps.append("缓冲液或添加剂尚未核对")
    direct = record["endpoint"] == "direct_adsorption"
    if not direct:
        gaps.append("测量端点不同，不能当作直接吸附标签")
    comparable = direct and not gaps and record["review_status"] == "reviewed"
    return {"id": record["id"], "study_id": record["study_id"], "protein_name": record["protein_name"],
            "direction": record["direction"], "endpoint": record["endpoint"], "comparable": comparable,
            "reference_sequence_match": exact_sequence, "gaps": gaps, "limitations": record["limitations"],
            "source": source, "method": record["method"], "locator": record["locator"]}


def compatibility(request: Request, profile: dict) -> dict:
    length = len(request.sequence)
    apolar = sum(aa in APOLAR for aa in request.sequence) / length
    aromatic = sum(aa in AROMATIC for aa in request.sequence) / length
    charge = net_charge(request.sequence, request.ph) if request.ph is not None else None
    reasons, unknowns = [], []
    # Generic backbone chemistry only: no measured wettability or exposed area is invented.
    if profile["nonpolar_backbone"] and apolar >= 0.25:
        reasons.append("序列中非极性残基与材料碳链提供初步接触依据；表面暴露尚未确认")
    if profile["aromatic"] and aromatic >= 0.05:
        reasons.append("序列芳香残基与材料芳香结构提供初步接触依据；并非吸附强度结论")
    if profile["functional_group"] != "none":
        unknowns.append("表面修饰可能改变可接近的聚合物接触区域")
    zeta = profile["zeta_mv"]
    if charge is None:
        electrostatic = "unknown"
        unknowns.append("补充 pH 可检查电荷相关判断")
    elif zeta is None:
        electrostatic = "unknown"
        unknowns.append("颗粒电性未知，未计入静电支持")
    elif abs(charge) < 0.5 or abs(zeta) < 5:
        electrostatic = "weak_or_neutral"
    elif charge * zeta < 0:
        electrostatic = "potential_support"
    else:
        electrostatic = "potential_opposition"
    screened = request.ionic_strength_m is not None and request.ionic_strength_m >= 0.1
    if electrostatic == "potential_support" and not screened:
        if request.ionic_strength_m is not None:
            reasons.append("输入电荷符号提供静电接触依据；ζ 电位仅作为条件代理")
        else:
            unknowns.append("盐浓度缺失，静电依据仅为条件假设")
    if screened:
        unknowns.append("较高盐浓度下不按电荷符号提升优先级")
    if request.ionic_strength_m is None:
        unknowns.append("离子强度未提供")
    return {"reasons": reasons, "unknowns": unknowns, "electrostatic": electrostatic,
            "features": {"length": length, "apolar_fraction": round(apolar, 6), "aromatic_fraction": round(aromatic, 6),
                         "estimated_net_charge": round(charge, 4) if charge is not None else None},
            "method": "sequence_composition_heuristic", "empirically_validated": False}


def assess(request: Request, profile: dict, records: list[dict], sources: dict) -> dict:
    matches = [match_record(request, profile, record, sources[record["source_id"]]) for record in records
               if record["polymer"] == profile["id"] and record["review_status"] == "reviewed"]
    comparable = [m for m in matches if m["comparable"]]
    supports = {m["study_id"] for m in comparable if m["direction"] == "supports"}
    opposes = {m["study_id"] for m in comparable if m["direction"] in {"opposes", "mixed"}}
    signal = compatibility(request, profile)
    if supports and not opposes:
        tier, state, label = 0, "supported", "有接近条件的支持证据"
    elif opposes:
        tier, state, label = 2, "conflicting" if supports else "opposed", "存在冲突或不利证据"
    elif signal["reasons"] and signal["electrostatic"] != "potential_opposition":
        tier, state, label = 1, "untested", "可作为起步测试"
    else:
        tier, state, label = 2, "untested", "补充信息后再比较"
    # Sign-only sensitivity scenarios are assumptions, not sampled confidence intervals.
    if profile["zeta_mv"] is None and request.ph is not None:
        scenarios = []
        for name, value in (("负电情景", -30.0), ("接近中性情景", 0.0), ("正电情景", 30.0)):
            modified = {**profile, "zeta_mv": value}
            c = compatibility(request, modified)
            proposed = 1 if c["reasons"] and c["electrostatic"] != "potential_opposition" else 2
            scenarios.append({"name": name, "assumed_zeta_mv": value, "electrostatic": c["electrostatic"],
                              "heuristic_tier": proposed})
        conditional = len({s["heuristic_tier"] for s in scenarios}) > 1
    else:
        scenarios, conditional = [], request.ph is None or request.ionic_strength_m is None
    reason = "；".join(signal["reasons"]) if not comparable else label
    if not reason:
        reason = "现有序列与材料信息不足以区分吸附潜力；没有证据不代表不吸附"
    return {"material": profile, "scientific_tier": tier, "label": label, "evidence_state": state,
            "rationale": reason, "compatibility": signal, "evidence": matches,
            "independent_comparable_studies": len(supports | opposes),
            "independent_context_studies": len({m["study_id"] for m in matches}),
            "conditional": conditional, "sensitivity_scenarios": scenarios,
            "probability": None, "predicted_adsorption_amount": None,
            "next_action": "先核对产品电性与缓冲液，再进行固定条件下的吸附测试" if conditional else "在相同条件下测试，并保留蛋白及颗粒背景对照",
            "selected": False, "schedule_reason": ""}


def recommend(payload: dict, *, evidence: dict | None = None, sources: dict | None = None) -> dict:
    request = Request.from_dict(payload)
    records, source_map = load_bank(evidence, sources)
    library = {m["id"]: m for m in catalog()["materials"]}
    assessments = [assess(request, material_profile(request, library[m]), records, source_map) for m in request.materials]
    # A cost preference applies only within equal scientific support; unknown cost is last.
    def order(row: dict) -> tuple:
        cost = row["material"]["relative_cost"]
        cost_key = (cost is None, cost or 0) if request.preference == "lower_cost" else (False, 0)
        return (not row["material"]["available"], row["scientific_tier"], *cost_key, row["material"]["id"])
    assessments.sort(key=order)
    available = [r for r in assessments if r["material"]["available"]]
    top_tier = available[0]["scientific_tier"] if available else None
    # Only shortlist actionable support/heuristics; unknown-only results remain a comparison list.
    shortlist = [r for r in available if r["scientific_tier"] < 2][:request.max_tests]
    for position, row in enumerate(assessments, 1):
        row["display_order"] = position
        row["support_group"] = row["scientific_tier"]
        if not row["material"]["available"]:
            row["schedule_reason"] = "客户标记为不可获得，本次不安排"
        elif row in shortlist:
            row["selected"] = True
            row["schedule_reason"] = "按证据分组选择；同组材料并列"
            if request.preference == "lower_cost" and row["material"]["relative_cost"] is not None:
                row["schedule_reason"] += "，客户提供的相对成本用于安排先后"
            else:
                row["schedule_reason"] += "，材料代码仅用于稳定展示顺序，不代表吸附能力差异"
        else:
            row["schedule_reason"] = "超出本次组合预算" if row["scientific_tier"] < 2 else "需要补充依据，不解释为低吸附能力"
    normalized = asdict(request)
    fingerprint = hashlib.sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    bank_hash = hashlib.sha256(json.dumps({"records": records, "sources": source_map}, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    count = len(shortlist)
    status = "建议从以下组合开始验证" if count else "先补充信息，当前无法可靠筛出优先组合"
    return {"product_version": PRODUCT_VERSION, "rule_version": RULE_VERSION,
            "rule_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "status": status,
            "validation_status": "decision_support_prototype_not_empirically_validated",
            "query": normalized, "input_sha256": fingerprint, "evidence_sha256": bank_hash,
            "catalog_sha256": hashlib.sha256(json.dumps(catalog(), sort_keys=True).encode()).hexdigest(),
            "sequence_sha256": hashlib.sha256(request.sequence.encode()).hexdigest(),
            "selected_materials": [r["material"]["id"] for r in shortlist], "results": assessments,
            "customer_summary": f"已比较 {len(assessments)} 种材料，安排 {count} 个起步组合。" +
                ("当前安排来自未验证的兼容性规则，请通过实测检验。" if top_tier == 1 else ""),
            "minimum_next_input": "颗粒产品型号/实测电性及缓冲液" if any(r["conditional"] for r in available) else "固定蛋白与颗粒浓度、时间和检测方法",
            "measurement_goal": "测定固定条件下蛋白与颗粒的关联，并用蛋白单独、颗粒单独及检测背景对照排除信号干扰；不把上清变化直接等同去除率。",
            "boundaries": ["推荐是测试安排，不是吸附概率或去除率", "同组材料允许并列，成本只影响安排",
                           "聚合物组成不等于实测颗粒表面性质", "序列组成不等于暴露接触区域",
                           "背景文献与该输入蛋白的直接证据分开展示"],
            "privacy": "本次请求在本机计算，未上传序列或自动保存客户输入"}
