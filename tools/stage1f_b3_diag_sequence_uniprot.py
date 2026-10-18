"""Diagnostic only: establish the true relation between the frozen sequences, UniProt's
current entries, and the masses. Writes to a scratch path; changes nothing in the pipeline."""
import json, time, csv
from pathlib import Path
import requests
ROOT = Path(r"C:\Users\董伯言\Desktop\AI moringa")
OUT = ROOT/"outputs/stage1f/b3/diag_sequence_uniprot.json"
mass = json.loads((ROOT/"outputs/stage1f/b3/uniprot_mass.json").read_text(encoding="utf-8"))
g2a = mass["group_id_to_primary_accession"]
seqs = json.loads((ROOT/"outputs/stage0/resolved_sequences.json").read_text(encoding="utf-8"))["by_protein_id"]
UA = "moringa-research/1.0 (academic use)"
records = {}
if OUT.is_file():
    records = json.loads(OUT.read_text(encoding="utf-8")).get("records", {})
todo = [a for a in sorted(set(g2a.values())) if a not in records]
print("to fetch:", len(todo))
for i, acc in enumerate(todo):
    try:
        r = requests.get("https://rest.uniprot.org/uniprotkb/search",
            params={"query": f"accession:{acc}", "format":"json", "size":1},
            headers={"User-Agent": UA}, timeout=120)
        hits = r.json().get("results", []) if r.status_code==200 else []
        if not hits:
            records[acc] = {"http": r.status_code, "found": False}
        else:
            h = hits[0]; sq = h.get("sequence") or {}
            records[acc] = {"http": r.status_code, "found": True,
                            "entryType": h.get("entryType"),
                            "primaryAccession": h.get("primaryAccession"),
                            "inactiveReason": h.get("inactiveReason"),
                            "seq_len": sq.get("length"), "molWeight": sq.get("molWeight"),
                            "crc64": sq.get("crc64"), "seq": sq.get("value"),
                            "sequenceVersion": sq.get("sequenceVersion")}
    except Exception as e:
        records[acc] = {"error": f"{type(e).__name__}: {e}"}
    if (i+1) % 25 == 0:
        OUT.write_text(json.dumps({"records": records}, indent=1), encoding="utf-8")
        print(f"  {i+1}/{len(todo)}", flush=True)
    time.sleep(0.12)
OUT.write_text(json.dumps({"records": records}, indent=1), encoding="utf-8")
print("wrote", OUT)
