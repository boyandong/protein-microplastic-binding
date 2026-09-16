from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from .models import RankedProtein


RANKING_FIELDS = [
    "rank", "protein_id", "name", "uniprot_id", "organism", "source_type",
    "scored_sequence_source", "length", "score", "percentile", "binding_rank",
    "removal_rank", "confidence", "top_hotspot", "top_hotspot_score", "reasons",
    "warnings", "theoretical_pi", "model_ph", "net_charge_at_model_ph", "mean_hydropathy",
    "hydrophobic_fraction", "aromatic_fraction", "hbond_fraction",
    "cysteine_fraction", "normalized_entropy", "transmembrane_like",
    "aggregation_prone", "prior_evidence", "feasibility", "panel_role"
]


def _row(item: RankedProtein) -> dict[str, object]:
    top = item.hotspots[0]
    record, features = item.record, item.features
    return {
        "rank": item.rank,
        "protein_id": record.protein_id,
        "name": record.name,
        "uniprot_id": record.uniprot_id,
        "organism": record.organism,
        "source_type": record.source_type,
        "scored_sequence_source": "construct_sequence" if record.construct_sequence else "sequence",
        "length": int(features["length"]),
        "score": round(item.score, 3),
        "percentile": round(item.percentile, 2),
        "binding_rank": item.binding_rank,
        "removal_rank": "Unknown",
        "confidence": item.confidence,
        "top_hotspot": f"aa {top.start}-{top.end}: {top.sequence}",
        "top_hotspot_score": round(top.score, 3),
        "reasons": "; ".join(item.reasons),
        "warnings": "; ".join(item.warnings),
        "theoretical_pi": round(features["theoretical_pi"], 3),
        "model_ph": features["model_ph"],
        "net_charge_at_model_ph": round(features["net_charge_at_model_ph"], 3),
        "mean_hydropathy": round(features["mean_hydropathy"], 3),
        "hydrophobic_fraction": round(features["hydrophobic_fraction"], 4),
        "aromatic_fraction": round(features["aromatic_fraction"], 4),
        "hbond_fraction": round(features["hbond_fraction"], 4),
        "cysteine_fraction": round(features["cysteine_fraction"], 4),
        "normalized_entropy": round(features["normalized_entropy"], 4),
        "transmembrane_like": bool(features["transmembrane_like"]),
        "aggregation_prone": bool(features["aggregation_prone"]),
        "prior_evidence": record.prior_evidence,
        "feasibility": "" if record.feasibility is None else record.feasibility,
        "panel_role": item.panel_role,
    }


def write_csv(path: Path, items: list[RankedProtein]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RANKING_FIELDS)
        writer.writeheader()
        writer.writerows(_row(item) for item in items)


def write_hotspots(path: Path, items: list[RankedProtein]) -> None:
    fields = ["protein_id", "protein_rank", "hotspot_rank", "start", "end", "window_size", "sequence", "score",
              "hydrophobicity", "aromaticity", "positive_charge", "hbond_potential", "amphipathicity", "net_charge"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in items:
            for hotspot_rank, hotspot in enumerate(item.hotspots, start=1):
                writer.writerow({
                    "protein_id": item.record.protein_id,
                    "protein_rank": item.rank,
                    "hotspot_rank": hotspot_rank,
                    "start": hotspot.start,
                    "end": hotspot.end,
                    "window_size": hotspot.window_size,
                    "sequence": hotspot.sequence,
                    "score": round(hotspot.score, 3),
                    "hydrophobicity": round(hotspot.features["hydrophobicity"], 4),
                    "aromaticity": round(hotspot.features["aromaticity"], 4),
                    "positive_charge": round(hotspot.features["positive_charge"], 4),
                    "hbond_potential": round(hotspot.features["hbond_potential"], 4),
                    "amphipathicity": round(hotspot.features["amphipathicity"], 4),
                    "net_charge": round(hotspot.features["net_charge"], 3),
                })


def write_cards(path: Path, panel: list[RankedProtein]) -> None:
    lines = ["# 第一轮 PS 实验候选卡片", "", "> 这是未校准的候选排序，不是结合概率；Removal 一律为 Unknown。", ""]
    for item in panel:
        top = item.hotspots[0]
        lines.extend([
            f"## {item.record.protein_id} — {item.record.name or 'Unnamed protein'}",
            "",
            f"- 实验角色：{item.panel_role}",
            f"- PS Binding 排名：**{item.binding_rank}**（全组 #{item.rank}，机制分数 {item.score:.1f}/100）",
            "- Removal：**Unknown**",
            f"- 置信度：**{item.confidence}**",
            f"- 首选热点：aa {top.start}–{top.end} `{top.sequence}`",
            f"- 主要依据：{'；'.join(item.reasons)}",
            f"- 风险/限制：{'；'.join(item.warnings)}",
            "",
        ])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_html(path: Path, ranked: list[RankedProtein], panel: list[RankedProtein], config: dict) -> None:
    def esc(value: object) -> str:
        return html.escape(str(value))

    rows = []
    for item in ranked:
        row = _row(item)
        rows.append(
            f"<tr><td>{row['rank']}</td><td>{esc(row['protein_id'])}</td><td>{esc(row['name'])}</td>"
            f"<td><span class='pill {row['binding_rank'].lower()}'>{row['binding_rank']}</span></td>"
            f"<td>{row['score']}</td><td>{row['confidence']}</td><td class='seq'>{esc(row['top_hotspot'])}</td>"
            f"<td>{esc(row['reasons'])}</td><td>{esc(row['warnings'])}</td></tr>"
        )
    cards = []
    for item in panel:
        top = item.hotspots[0]
        cards.append(
            f"<article><div class='role'>{esc(item.panel_role)}</div><h3>{esc(item.record.protein_id)}</h3>"
            f"<p><b>{item.binding_rank}</b> · #{item.rank} · {item.score:.1f}/100 · confidence {item.confidence}</p>"
            f"<p class='seq'>aa {top.start}–{top.end} · {esc(top.sequence)}</p>"
            f"<p>{esc('；'.join(item.reasons))}</p></article>"
        )
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PS binding candidate report</title>
<style>
:root{{--ink:#17202a;--muted:#667085;--paper:#f7f8f5;--card:#fff;--green:#26734d;--amber:#ad6b00;--red:#a13d3d}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1400px;margin:auto;padding:36px 22px}} h1{{font-size:clamp(28px,4vw,48px);margin:0 0 8px}} .lede{{color:var(--muted);max-width:900px}}
.notice{{background:#fff5d9;border-left:4px solid var(--amber);padding:14px 18px;margin:24px 0;border-radius:8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin:18px 0 34px}} article{{background:var(--card);padding:18px;border-radius:14px;box-shadow:0 5px 20px #17202a12}}
.role{{font-size:12px;text-transform:uppercase;color:var(--muted)}} .seq{{font-family:ui-monospace,Consolas,monospace;overflow-wrap:anywhere}}
.table-wrap{{overflow:auto;background:white;border-radius:14px;box-shadow:0 5px 20px #17202a12}} table{{border-collapse:collapse;width:100%;min-width:1100px}} th,td{{padding:10px 12px;text-align:left;border-bottom:1px solid #e7e8e5;vertical-align:top}} th{{position:sticky;top:0;background:#202b35;color:white}}
.pill{{padding:3px 9px;border-radius:99px;color:white;font-weight:700}} .high{{background:var(--green)}} .medium{{background:var(--amber)}} .low{{background:var(--red)}} footer{{color:var(--muted);margin-top:20px}}
</style></head><body><main>
<h1>PS binding 候选排序</h1><p class="lede">{len(ranked)} 条序列 · {esc(config['model_name'])} v{esc(config['model_version'])} · 机制规则与多尺度局部热点</p>
<div class="notice"><b>科研边界：</b>这是批次内候选优先级，不是结合概率。热点不是已验证结合位点；Removal 没有被预测。</div>
<h2>建议第一轮实验面板</h2><div class="grid">{''.join(cards)}</div>
<h2>全量排名</h2><div class="table-wrap"><table><thead><tr><th>#</th><th>ID</th><th>名称</th><th>Binding</th><th>分数</th><th>置信度</th><th>首选热点</th><th>主要依据</th><th>警告</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<footer>请将 run_manifest.json 与实验记录一同归档，以保证盲法前瞻验证可追溯。</footer>
</main></body></html>"""
    path.write_text(document, encoding="utf-8")


def write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
