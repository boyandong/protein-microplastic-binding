"""Bounded archival of an official primary source, outside customer runtime."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
URL = "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0070762&type=manuscript"


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if not args.fetch:
        print("Source: " + URL + "\nUse --fetch to archive official CC BY JATS XML; no customer data sent.")
        return 0
    directory = ROOT / "data/customer_sources"
    directory.mkdir(parents=True, exist_ok=True)
    request = Request(URL, headers={"User-Agent": "MaterialMatch-source-audit/1.0"})
    try:
        with urlopen(request, timeout=30) as response:
            data = response.read(4 * 1024 * 1024 + 1)
            if len(data) > 4 * 1024 * 1024 or b"<article" not in data or b"0070762" not in data:
                raise ValueError("Response is not the expected bounded JATS article")
            redirected = urlsplit(response.url)
            record = {"source_id": "shikiya2013", "url": URL, "final_url": urlunsplit((redirected.scheme, redirected.netloc, redirected.path, "", "")),
                      "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(data),
                      "sha256": hashlib.sha256(data).hexdigest(), "license": "CC BY", "parsed_into_numeric_labels": False}
        path = directory / "shikiya2013.xml"
        if path.exists() and path.read_bytes() != data:
            raise ValueError("Existing source differs; refusing silent replacement")
        path.write_bytes(data)
        (directory / "manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record, ensure_ascii=False))
        return 0
    except (OSError, ValueError) as exc:
        print("Source archival incomplete: " + str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
