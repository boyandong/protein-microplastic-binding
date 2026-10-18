"""Read-only verification of archived research artifacts."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    snapshot = json.loads((ROOT / "docs/product/research_snapshot.json").read_text(encoding="utf-8"))
    changed = []
    for name, expected in snapshot["files"].items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            changed.append(name)
    print(json.dumps({"baseline_head": snapshot["baseline_head"], "files_checked": len(snapshot["files"]),
                      "changed": changed, "unchanged": not changed}, ensure_ascii=False, indent=2))
    return bool(changed)


if __name__ == "__main__":
    raise SystemExit(main())
