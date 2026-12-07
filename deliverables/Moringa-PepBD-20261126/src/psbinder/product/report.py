"""Portable reports and a CSV customer shortlist."""
from __future__ import annotations

import csv
from html import escape
import json
from pathlib import Path


def report_html(result: dict) -> str:
    cards = []
    for row in result["results"]:
        material = row["material"]
        sources = "".join(f'<li><a href="{escape(e["source"]["url"], quote=True)}">{escape(e["source"]["title"])}</a>'
                          f' — {escape(e["protein_name"])}；{escape("；".join(e["gaps"]))}</li>' for e in row["evidence"])
        unknowns = "；".join(row["compatibility"]["unknowns"]) or "请保持检测条件一致"
        cards.append(f'<article><div class="tag">{"本次安排" if row["selected"] else "备选 / 待补充"}</div>'
                     f'<h2>{escape(material["id"])} · {escape(material["name"])}</h2>'
                     f'<p>{escape(row["label"])}</p><p>{escape(row["rationale"])}</p>'
                     f'<p><b>安排依据：</b>{escape(row["schedule_reason"])}</p>'
                     f'<p><b>待补充：</b>{escape(unknowns)}</p>'
                     f'<details><summary>查看来源与适用边界</summary><ul>{sources or "<li>暂无匹配的已核验记录；这不代表不能吸附。</li>"}</ul></details></article>')
    query = result["query"]
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>材料测试建议 · {escape(query['protein_name'])}</title><style>
body{{font:16px/1.7 system-ui,sans-serif;color:#203634;background:#f4f6f2;margin:0}}main{{max-width:960px;margin:40px auto;padding:24px}}
h1{{font-size:36px}}article{{background:white;border:1px solid #d8e1d8;border-radius:16px;padding:24px;margin:18px 0}}.tag{{color:#167364;font-weight:600}}a{{color:#116e63}}details{{border-top:1px solid #e3e9e3;padding-top:12px}}small{{color:#58706b}}
</style><main><small>材料测试助手 · 本机决策支持</small><h1>{escape(query['protein_name'])} 的材料测试建议</h1>
<p>{escape(result['customer_summary'])}</p><p>粒径 {query['diameter_um']:g} μm · 表面 {escape(query['functional_group'])} · 最多 {query['max_tests']} 个组合</p>
<p><b>使用边界：</b>起步建议尚待实验验证，不是吸附概率或去除率。同组展示顺序不表示吸附能力差异。</p>
{''.join(cards)}<p><b>下一步：</b>{escape(result['measurement_goal'])}</p>
<small>规则 {escape(result['rule_version'])} · 输入指纹 {escape(result['input_sha256'][:16])} · 来源指纹 {escape(result['evidence_sha256'][:16])}</small></main></html>'''


def write_report(result: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "recommendation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (directory / "report.html").write_text(report_html(result), encoding="utf-8")
    with (directory / "shortlist.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["material", "selected", "support_group", "label", "rationale", "schedule_reason", "conditional", "next_action"])
        for row in result["results"]:
            writer.writerow([row["material"]["id"], row["selected"], row["support_group"], row["label"], row["rationale"], row["schedule_reason"], row["conditional"], row["next_action"]])
