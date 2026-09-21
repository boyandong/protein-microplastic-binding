"""Fetch the UniProt ``Mass`` field for the frozen 271 proteins.

Why this is needed: the published ``asa_sum_normalized`` feature is
``asa_sum / Mass``, where ``Mass`` is UniProt's integer protein mass in daltons — not
BioPython's molecular weight and not the release's normalized ``mass`` column. That was
established two ways rather than assumed:

* the author code computes ``df['asa_sum_normalized'] = df['asa_sum'] / df['Mass']`` on a
  frame that carries both the raw ``Mass`` and the normalized ``mass``, and uses the
  capital-M raw column;
* dividing the release's own ``asa_sum`` by its ``asa_sum_normalized`` returns **integer**
  values between 11,175 and 515,605 Da, with a median of 111.2 Da per residue and a
  correlation of 0.9993 with sequence length. A normalized column could not produce that.

So the feature needs a data field this repository does not already hold, and it is fetched
here rather than approximated. Nothing is invented for an accession that cannot be
resolved: unresolved accessions are listed and counted, and the caller decides.

Usage::

    python tools/stage1f_b3_mass.py
    python tools/stage1f_b3_mass.py --check
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
B3 = ROOT / "outputs" / "stage1f" / "b3"
PLAN_PATH = B3 / "batch_plan.json"
MASS_PATH = B3 / "uniprot_mass.json"
RAW_DIR = B3 / "uniprot_queries"

ENDPOINT = "https://rest.uniprot.org/uniprotkb/stream"
USER_AGENT = "mozilla-research/1.0 (academic use)"
CHUNK = 40
FIELDS = "accession,mass"


def load_accessions() -> tuple[list[str], dict[str, str]]:
    """Primary accession per frozen protein, and the group_id -> accession map.

    Two of the 271 group ids are composites — a primary accession concatenated with
    contaminant accessions and joined by ``;``, e.g.
    ``G5E513;CON__sp|P03988|IGHM_RABIT;CON__sp|P04221|MUCM_RABIT``. Those characters are
    not valid in a UniProt query, and the sequence resolved from the primary accession
    alone, so the primary accession is what is queried here. The mapping is returned so the
    substitution is recorded rather than hidden.
    """
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    group_ids = [p for batch in plan["batches"] for p in batch["protein_ids"]]

    identity = json.loads((ROOT / "outputs/stage1" / "identity_report.json")
                          .read_text(encoding="utf-8"))
    primary = {group["group_id"]: (group.get("accessions") or [group["group_id"]])[0]
               for group in identity["included"]}

    mapping = {g: primary.get(g, g) for g in group_ids}
    accessions = [mapping[g] for g in group_ids]
    return accessions, mapping


def fetch_chunk(accessions: list[str]) -> str:
    query = " OR ".join(f"accession:{a}" for a in accessions)
    response = requests.get(
        ENDPOINT,
        params={"query": f"({query})", "fields": FIELDS, "format": "tsv"},
        headers={"User-Agent": USER_AGENT}, timeout=300)
    response.raise_for_status()
    return response.text


def parse_tsv(text: str) -> dict[str, int]:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return {}
    header = lines[0].split("\t")
    try:
        entry_index = header.index("Entry")
        mass_index = header.index("Mass")
    except ValueError:
        return {}
    masses: dict[str, int] = {}
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) <= max(entry_index, mass_index):
            continue
        try:
            masses[parts[entry_index]] = int(parts[mass_index])
        except ValueError:
            continue
    return masses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report only, fetch nothing")
    parser.add_argument("--refresh", action="store_true",
                        help="re-query accessions recorded as unresolved")
    args = parser.parse_args()

    accessions, mapping = load_accessions()
    print(f"proteins in the frozen plan: {len(mapping)}")
    print(f"distinct primary accessions: {len(set(accessions))}")

    existing: dict = {}
    if MASS_PATH.is_file():
        existing = json.loads(MASS_PATH.read_text(encoding="utf-8"))

    if args.check:
        masses = existing.get("masses", {})
        missing = [a for a in accessions if a not in masses]
        print(f"resolved  : {len(masses)}")
        print(f"unresolved: {len(missing)}")
        if missing:
            print("  " + ", ".join(missing))
        return 0 if not missing else 2

    pending = accessions
    if existing.get("masses") and not args.refresh:
        pending = [a for a in accessions if a not in existing["masses"]]
        print(f"already resolved: {len(accessions) - len(pending)}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    masses: dict[str, int] = dict(existing.get("masses", {}))
    queries: list[dict] = list(existing.get("queries", []))

    for start in range(0, len(pending), CHUNK):
        chunk = pending[start:start + CHUNK]
        label = f"chunk_{start // CHUNK:02d}"
        path = RAW_DIR / f"{label}.tsv"
        if path.is_file() and not args.refresh:
            text = path.read_text(encoding="utf-8")
        else:
            print(f"querying {label}: {len(chunk)} accessions ...", flush=True)
            text = fetch_chunk(chunk)
            path.write_text(text, encoding="utf-8")
            time.sleep(1.0)
        parsed = parse_tsv(text)
        masses.update(parsed)
        queries.append({
            "chunk": label,
            "requested": len(chunk),
            "returned": len(parsed),
            "raw_path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "endpoint": ENDPOINT,
            "fields": FIELDS,
            "format": "tsv",
        })

    missing = sorted(a for a in accessions if a not in masses)
    payload = {
        "stage": "MORINGA-STAGE1F-A2-UNIPROT-MASS",
        "purpose": ("the UniProt Mass field required by the published asa_sum_normalized "
                    "feature: asa_sum_normalized = asa_sum / Mass"),
        "field_definition": "UniProt 'Mass': the protein's mass in daltons, an integer",
        "why_not_substituted": ("BioPython's molecular weight differs from UniProt's Mass "
                                "(515598.2103 vs 515605 for the release's largest protein), "
                                "and the release's 'mass' column is Mass divided by the "
                                "release cohort maximum; neither is the published divisor"),
        "endpoint": ENDPOINT,
        "fields": FIELDS,
        "n_requested": len(accessions),
        "n_resolved": len(masses),
        "n_unresolved": len(missing),
        "unresolved_accessions": missing,
        "group_id_to_primary_accession": mapping,
        "masses": masses,
        "queries": queries,
    }
    MASS_PATH.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nresolved  : {len(masses)}")
    print(f"unresolved: {len(missing)}")
    if missing:
        print("  " + ", ".join(missing))
    print(f"wrote {MASS_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
