"""Customer command line, requiring only the Python standard library."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .core import catalog, load_bank, recommend
from .report import write_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="psbinder", description="材料测试助手：输入蛋白序列与条件，获取可追溯的测试安排。")
    commands = parser.add_subparsers(dest="command")
    runner = commands.add_parser("recommend", help="从 JSON 请求或单条 FASTA 生成建议")
    runner.add_argument("input", type=Path)
    runner.add_argument("--out-dir", type=Path, default=Path("outputs/customer"))
    runner.add_argument("--materials", nargs="+")
    runner.add_argument("--ph", type=float)
    runner.add_argument("--ionic-strength-m", type=float)
    runner.add_argument("--diameter-um", type=float)
    runner.add_argument("--max-tests", type=int)
    runner.add_argument("--preference", choices=["evidence_first", "lower_cost"])
    runner.add_argument("--functional-group", choices=["none", "sulfate", "carboxyl", "amine", "hydroxyl"])
    runner.add_argument("--evidence", type=Path, help="经核验的新格式证据库；不接受历史混合标签库")
    runner.add_argument("--sources", type=Path)
    server = commands.add_parser("serve", help="打开本机客户界面")
    server.add_argument("--port", type=int, default=8765)
    commands.add_parser("catalog", help="显示可比较材料")
    check = commands.add_parser("validate-evidence", help="校验证据模式与来源")
    check.add_argument("--evidence", type=Path)
    check.add_argument("--sources", type=Path)
    return parser


def read_json(path: Path | None) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8-sig")) if path else None


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        print("\n历史科研命令仍可用：rank / rank-v1 / evidence / ledger / env / validate")
        return 0
    try:
        if args.command == "serve":
            if not 0 <= args.port <= 65535:
                raise ValueError("端口需在 0–65535 之间")
            from .server import serve
            serve(args.port)
        elif args.command == "catalog":
            print(json.dumps(catalog(), ensure_ascii=False, indent=2))
        elif args.command == "validate-evidence":
            records, sources = load_bank(read_json(args.evidence), read_json(args.sources))
            print(f"证据模式有效：{len(records)} 条记录，{len(sources)} 个来源；模式有效不等同于预测有效。")
        elif args.command == "recommend":
            payload = read_json(args.input) if args.input.suffix.lower() == ".json" else {"sequence": args.input.read_text(encoding="utf-8-sig"), "protein_name": args.input.stem}
            if not isinstance(payload, dict):
                raise ValueError("请求需为 JSON 对象")
            for name in ("materials", "ph", "ionic_strength_m", "diameter_um", "max_tests", "preference", "functional_group"):
                value = getattr(args, name)
                if value is not None:
                    payload[name] = value
            result = recommend(payload, evidence=read_json(args.evidence), sources=read_json(args.sources))
            write_report(result, args.out_dir)
            print(result["customer_summary"])
            print("本次安排：" + (", ".join(result["selected_materials"]) or "先补充关键条件"))
            print(f"报告：{(args.out_dir / 'report.html').resolve()}")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 2
