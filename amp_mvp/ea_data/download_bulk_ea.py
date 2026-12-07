"""Download instant bulk E/A peptide datasets (Hemolytik 2.0, APEXDB, DRAMP) into amp_mvp/ea_data/raw/."""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent / "raw"

TARGETS = {
    "hemolytik2_complete.csv": "https://raw.githubusercontent.com/raghavagps/Hemolytik2/main/Hemolytik2_complete_data.csv",
    "apexdb.csv": "https://raw.githubusercontent.com/szczurek-lab/BattleAMP-apex/main/training_data/APEXDB.csv",
    "dramp_stability.txt": "http://dramp.cpu-bioinfor.org/downloads/download.php?filename=download_data/DRAMP3.0_new/stability_amps.txt",
    "dramp_specific.txt": "http://dramp.cpu-bioinfor.org/downloads/download.php?filename=download_data/DRAMP3.0_new/specific_amps.txt",
    "dramp_general.txt": "http://dramp.cpu-bioinfor.org/downloads/download.php?filename=download_data/DRAMP3.0_new/general_amps.txt",
}


def download_file(url: str, dest: Path, timeout: int = 60) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as fout:
        total = 0
        while True:
            chunk = resp.read(262144)
            if not chunk:
                break
            fout.write(chunk)
            total += len(chunk)
    return total


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for fname, url in TARGETS.items():
        dest = RAW_DIR / fname
        if dest.exists() and dest.stat().st_size > 0:
            sz = dest.stat().st_size
            print(f"[SKIP] {fname} already exists ({sz:,} bytes)", flush=True)
            summary[fname] = {"bytes": sz, "status": "cached"}
            continue
        t0 = time.monotonic()
        try:
            sz = download_file(url, dest, timeout=90)
            el = time.monotonic() - t0
            print(f"[OK]   {fname} -> {sz:,} bytes in {el:.1f}s", flush=True)
            summary[fname] = {"bytes": sz, "elapsed_s": round(el, 2), "status": "downloaded"}
        except Exception as exc:
            print(f"[FAIL] {fname}: {exc}", flush=True)
            if dest.exists() and dest.stat().st_size == 0:
                dest.unlink()
            summary[fname] = {"error": str(exc), "status": "failed"}

    (RAW_DIR / "bulk_download_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
