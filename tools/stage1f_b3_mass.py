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


def recover_demerged(accessions: list[str], sequences: dict[str, str]) -> dict[str, dict]:
    """Recover masses for accessions UniProt has withdrawn, via UniParc cross-references.

    A demerged accession has no sequence and no mass in UniProtKB. UniParc groups sequences by
    identity, so its entry for the same sequence lists the live UniProtKB accessions that
    carry it. A live accession is accepted **only** when its sequence is byte-identical to
    ours; the mass is a property of the sequence, and accepting an accession on the strength of
    its name alone would attach a wrong mass to a right-looking feature.

    The UniParc query uses ``dbid:``, not ``accession:``; the latter finds only accessions that
    are still live and returns nothing for exactly the entries this function exists to handle.
    """
    recovered: dict[str, dict] = {}
    for accession in accessions:
        record: dict = {"accession": accession}
        try:
            response = requests.get(
                "https://rest.uniprot.org/uniparc/search",
                params={"query": f"dbid:{accession}", "format": "json", "size": 1},
                headers={"User-Agent": USER_AGENT}, timeout=120)
            entries = response.json().get("results", []) if response.status_code == 200 else []
            if not entries:
                record.update({"status": "no_uniparc_entry"})
                recovered[accession] = record
                continue
            entry = entries[0]
            record["uniparc_id"] = entry.get("uniParcId")
            record["has_active_cross_reference"] = bool(
                (entry.get("extraAttributes") or {}).get("hasActiveCrossRef", False))
            uniparc_sequence = (entry.get("sequence") or {}).get("value", "")
            record["uniparc_sequence_matches_ours"] = (uniparc_sequence == sequences[accession])
            candidates = [a for a in (entry.get("uniProtKBAccessions") or [])
                          if a.split(".")[0] != accession]
            record["candidate_live_accessions"] = candidates

            mass, used = None, None
            for candidate in candidates:
                kb = requests.get("https://rest.uniprot.org/uniprotkb/search",
                                  params={"query": f"accession:{candidate}", "format": "json",
                                          "size": 1},
                                  headers={"User-Agent": USER_AGENT}, timeout=120)
                hits = kb.json().get("results", []) if kb.status_code == 200 else []
                if not hits:
                    continue
                hit = hits[0]
                if (hit.get("sequence") or {}).get("value", "") == sequences[accession]:
                    mass = (hit.get("sequence") or {}).get("molWeight")
                    used = hit.get("primaryAccession")
                    break
            record["mass"] = mass
            record["mass_from"] = used
            record["status"] = "resolved" if mass is not None else "unresolved"

            if mass is None:
                # Why no value can be used, stated per accession. An accession whose current
                # entry carries a *different* sequence is the dangerous case: its mass looks
                # like a legitimate UniProt mass but belongs to another protein, so taking it
                # would attach a wrong number to a right-looking feature.
                current = requests.get(f"https://rest.uniprot.org/uniprotkb/{accession}",
                                       headers={"User-Agent": USER_AGENT}, timeout=120)
                if current.status_code == 200:
                    payload = current.json()
                    theirs = (payload.get("sequence") or {}).get("value")
                    if not theirs:
                        record["current_entry"] = "no_sequence"
                    elif theirs == sequences[accession]:
                        record["current_entry"] = "identical_sequence"
                        record["mass"] = (payload.get("sequence") or {}).get("molWeight")
                        record["mass_from"] = accession
                        record["status"] = "resolved" if record["mass"] else "unresolved"
                    else:
                        record["current_entry"] = "different_sequence"
                        record["current_entry_length"] = len(theirs)
                        record["our_length"] = len(sequences[accession])
                        record["current_entry_mol_weight"] = (
                            payload.get("sequence") or {}).get("molWeight")
                        record["mass_rejected_because"] = (
                            "the entry now under this accession describes a different "
                            "sequence, so its mass is not the mass of our sequence")
                else:
                    record["current_entry"] = f"http_{current.status_code}"
        except Exception as exc:  # noqa: BLE001
            record.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        recovered[accession] = record
        time.sleep(0.2)
    return recovered


def verify_sequences(mapping: dict[str, str], sequences: dict[str, str],
                     cached: dict[str, dict]) -> dict[str, dict]:
    """Check that UniProt's current sequence for each accession is the one we predict on.

    The published ``asa_sum_normalized`` is ``asa_sum / Mass`` and Mass belongs to a specific
    sequence. If UniProt's entry carried a different sequence from the one this project
    resolves, the published mass would not belong to our row and the feature would be quietly
    wrong. Nothing else in the pipeline checks this, so it is checked here and recorded per
    accession rather than summarised.
    """
    results: dict[str, dict] = {accession: record for accession, record in cached.items()
                                if record.get("status") != "error"}
    retried = len(cached) - len(results)
    if retried:
        print(f"  retrying {retried} accession(s) whose earlier check errored", flush=True)
    for group_id, accession in sorted(mapping.items()):
        if accession in results:
            continue
        ours = sequences[group_id]
        try:
            response = requests.get(
                "https://rest.uniprot.org/uniprotkb/search",
                params={"query": f"accession:{accession}", "format": "json", "size": 1,
                        "fields": "accession,sequence"},
                headers={"User-Agent": USER_AGENT}, timeout=120)
            hits = response.json().get("results", []) if response.status_code == 200 else []
        except Exception as exc:  # noqa: BLE001
            results[accession] = {"status": "error", "error": f"{type(exc).__name__}"}
            continue
        if not hits:
            results[accession] = {"status": "no_entry"}
            continue
        theirs = (hits[0].get("sequence") or {}).get("value", "")
        if not theirs:
            results[accession] = {"status": "no_sequence_in_entry"}
        elif theirs == ours:
            results[accession] = {"status": "identical", "length": len(ours)}
        else:
            results[accession] = {"status": "differs", "ours_length": len(ours),
                                  "theirs_length": len(theirs)}
        time.sleep(0.15)
    return results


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
    print(f"\nnot in current UniProtKB: {len(missing)}")
    print("recovering withdrawn accessions through UniParc cross-references ...", flush=True)
    recovered: dict[str, dict] = dict(existing.get("demerged_recovery", {}))
    to_recover = [a for a in missing
                  if recovered.get(a, {}).get("status") != "resolved"
                  or "current_entry" not in recovered.get(a, {})]
    if to_recover and not args.check:
        resolved = json.loads((ROOT / "outputs" / "stage0" / "resolved_sequences.json")
                              .read_text(encoding="utf-8"))["by_protein_id"]
        sequences = {mapping[g]: resolved[g] for g in mapping}
        recovered.update(recover_demerged(to_recover, sequences))
    for accession, record in recovered.items():
        if record.get("status") == "resolved" and accession not in masses:
            masses[accession] = int(record["mass"])

    still = sorted(a for a in accessions if a not in masses)

    resolved_sequences = json.loads((ROOT / "outputs" / "stage0" / "resolved_sequences.json")
                                    .read_text(encoding="utf-8"))["by_protein_id"]
    sequence_check = existing.get("sequence_check", {})
    if not args.check:
        print("\nverifying every accession's UniProt sequence against ours ...", flush=True)
        sequence_check = verify_sequences(
            mapping, {g: resolved_sequences[g] for g in mapping}, sequence_check)
    statuses: dict[str, int] = {}
    for record in sequence_check.values():
        statuses[record["status"]] = statuses.get(record["status"], 0) + 1

    payload = {
        "stage": "MORINGA-STAGE1F-A2-UNIPROT-MASS",
        "purpose": ("the UniProt Mass field required by the published asa_sum_normalized "
                    "feature: asa_sum_normalized = asa_sum / Mass"),
        "field_definition": "UniProt 'Mass': the protein's mass in daltons, an integer",
        "why_not_substituted": ("BioPython's molecular weight differs from UniProt's Mass "
                                "(515598.2103 vs 515605 for the release's largest protein), "
                                "and the release's 'mass' column is Mass divided by the "
                                "release cohort maximum; neither is the published divisor"),
        "demerged_recovery_rule": (
            "a withdrawn accession has no mass; UniParc groups identical sequences, so a live "
            "cross-referenced accession is accepted only when its sequence is byte-identical "
            "to ours"),
        "endpoint": ENDPOINT,
        "fields": FIELDS,
        "n_requested": len(accessions),
        "n_resolved": len(masses),
        "n_unresolved": len(still),
        "n_resolved_from_demerged_recovery": sum(
            1 for a, r in recovered.items() if r.get("status") == "resolved"),
        "unresolved_accessions": still,
        "group_id_to_primary_accession": mapping,
        "masses": masses,
        "demerged_recovery": recovered,
        "sequence_check": sequence_check,
        "sequence_check_summary": statuses,
        "sequence_check_note": (
            "the published asa_sum_normalized divides by the mass of a specific sequence; an "
            "accession whose current entry carried a different sequence would make that mass "
            "wrong for our row"),
        "queries": queries,
    }
    MASS_PATH.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nresolved  : {len(masses)}  (of which {payload['n_resolved_from_demerged_recovery']}"
          " recovered via UniParc cross-references)")
    print(f"unresolved: {len(still)}")
    if still:
        print("  " + ", ".join(still))
    print(f"wrote {MASS_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
