"""Evaluate a frozen customer panel. Example templates contain no actual outcomes."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psbinder.product.evaluation import evaluate_panel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/customer_validation/evaluation.json")
    args = parser.parse_args()
    try:
        result = evaluate_panel(json.loads(args.panel.read_text(encoding="utf-8-sig")))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["means"], ensure_ascii=False))
    print("描述性面板比较；不能自动宣告工具验证通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
