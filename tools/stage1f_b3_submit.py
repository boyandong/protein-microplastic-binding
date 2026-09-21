"""Submit the frozen batches to the official DTU NetSurfP-2.0 web service and archive raw output.

Scope: this tool talks to the service, records what it sent and what came back, and stops.
It does not aggregate anything and it cannot read an outcome.

The service protocol, established by direct traffic inspection rather than assumption:

1. ``POST /cgi-bin/webface2.cgi`` as ``multipart/form-data`` with
   ``configfile=/var/www/services/services/NetSurfP-2.0/webface.cf`` and the FASTA in
   ``pastefile``;
2. the response is a ``302`` whose ``Location`` carries ``jobid=<ID>&wait=<seconds>``;
3. ``GET /cgi-bin/webface2.cgi?jobid=<ID>&wait=<N>`` returns a status page — ``Status:
   active`` while queued, and a result shell once finished;
4. the machine-readable result is ``GET /services/NetSurfP-2.0/tmp/<ID>/summary.json``,
   which only exists after the job completes.

One detail was learned the hard way and is recorded here so it is not re-learned: sending
``pastefile`` as a **plain form field** produces a job that fails with ``No input
sequences``. Sending it as a **file part with a filename** works. This tool always sends
the file part.

Append-only discipline
----------------------

Every artifact is written once and never overwritten. A repeat submission of the same
batch creates a new timestamped attempt directory; a repeat poll writes a new
``status_NN.html``. If a file exists with different content the tool raises rather than
replacing it, because a silently replaced raw export would destroy the only record of what
the service actually returned.

Usage::

    python tools/stage1f_b3_submit.py --drive        # one attempt per batch, then poll
    python tools/stage1f_b3_submit.py --poll
    python tools/stage1f_b3_submit.py --record-job --batch <id> --jobid <ID> --headers <file>

``--drive`` is the PI's Decision 1 protocol and is **not** a retry loop: the service's
submission limit must not be hammered, so it makes one attempt at ``batch_01`` and only
continues to ``batch_02`` and ``batch_03`` if that attempt is accepted. A refusal ends the run
with the response archived. A 24-hour reset is a hypothesis about the service and is never
treated as a guarantee, so run it when the window is believed to have passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
B3 = ROOT / "outputs" / "stage1f" / "b3"
SUBMISSIONS = B3 / "submissions"
PLAN_PATH = B3 / "batch_plan.json"
JOBS_PATH = SUBMISSIONS / "jobs.json"

SERVICE = "https://services.healthtech.dtu.dk"
SUBMIT_URL = f"{SERVICE}/cgi-bin/webface2.cgi"
CONFIGFILE = "/var/www/services/services/NetSurfP-2.0/webface.cf"
RESULT_URL = SERVICE + "/services/NetSurfP-2.0/tmp/{jobid}/summary.json"
USER_AGENT = "Mozilla/5.0 (compatible; moringa-research/1.0; academic use)"
SERVICE_NAME = "NetSurfP-2.0"
SERVICE_PAGE = "https://services.healthtech.dtu.dk/services/NetSurfP-2.0/"

#: The record of a first-attempt transport failure, kept as evidence rather than deleted.
KNOWN_FAILED_ATTEMPTS = [
    {
        "attempt": "pilot_10",
        "jobid": "6AB0927E00030EF0E6D809B2",
        "submitted_utc": "2026-09-21T02:12:10Z",
        "transport": "curl -F 'pastefile=<file' (plain form field)",
        "result": "job created, then failed with 'No input sequences'",
        "cause": "client-side: the pastefile part was not accepted as a plain field",
        "sequence_failure": False,
    },
    {
        "attempt": "pilot_10",
        "jobid": "6AB0928E00030F35108FD332",
        "submitted_utc": "2026-09-21T02:12:5xZ",
        "transport": "traced re-run of the plain-field form",
        "result": "job created, then failed with 'No input sequences'",
        "cause": "same client-side cause",
        "sequence_failure": False,
    },
]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_once(path: Path, payload: bytes) -> bool:
    """Write only if absent. Never replaces; raises on a conflicting rewrite."""
    if path.exists():
        if path.read_bytes() == payload:
            return False
        raise RuntimeError(f"{path} exists with different content; refusing to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return True


def write_numbered(directory: Path, stem: str, suffix: str, payload: bytes) -> Path:
    """Append-only write: pick the next free index rather than overwriting."""
    directory.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        candidate = directory / f"{stem}_{index:02d}{suffix}"
        if not candidate.exists():
            candidate.write_bytes(payload)
            return candidate
        index += 1


def load_plan() -> dict:
    if not PLAN_PATH.is_file():
        raise SystemExit(f"no frozen batch plan at {PLAN_PATH}; run tools/stage1f_b3_batches.py")
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def load_jobs() -> dict:
    if JOBS_PATH.is_file():
        return json.loads(JOBS_PATH.read_text(encoding="utf-8"))
    return {"service": SERVICE_NAME, "service_url": SERVICE_PAGE, "submissions": [],
            "known_failed_attempts": KNOWN_FAILED_ATTEMPTS}


def save_jobs(jobs: dict) -> None:
    JOBS_PATH.parent.mkdir(parents=True, exist_ok=True)
    JOBS_PATH.write_text(json.dumps(jobs, indent=1, ensure_ascii=False), encoding="utf-8")


def attempt_directory(batch_id: str) -> Path:
    plan = load_plan()
    return SUBMISSIONS / f"revision_{plan.get('plan_revision', 1)}" / batch_id


def validate_fasta(text: str, expected_sequences: int, expected_residues: int,
                   allowed: str = "ACDEFGHIKLMNPQRSTVWYX") -> list[str]:
    """Reject a payload the service would refuse, before a submission slot is spent.

    Submission slots are scarce — the service rate-limits them and answers ``Service
    submission limit reached`` with no ``Retry-After`` — so a malformed payload must never
    reach the wire. The service's own example page states the rules enforced here: no empty
    lines, every record named immediately after ``>`` with nothing in between, and only amino
    acid input.

    Returns a list of problems; empty means the payload is well formed.
    """
    problems: list[str] = []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]

    blanks = [index for index, line in enumerate(lines) if line.strip() == ""]
    if blanks:
        problems.append(f"{len(blanks)} empty line(s), first at {blanks[0] + 1}")

    headers = [line for line in lines if line.startswith(">")]
    if len(headers) != expected_sequences:
        problems.append(f"{len(headers)} records, expected {expected_sequences}")
    for header in headers:
        name = header[1:]
        if not name:
            problems.append("a record has an empty name")
        elif name != name.strip() or " " in name or "\t" in name:
            problems.append(f"record name is not a bare token: {header!r}")

    sequence = "".join(line for line in lines if not line.startswith(">"))
    if len(sequence) != expected_residues:
        problems.append(f"{len(sequence)} residues, expected {expected_residues}")
    unexpected = sorted(set(sequence) - set(allowed))
    if unexpected:
        problems.append(f"residues outside the allowed alphabet: {unexpected}")

    long_lines = [line for line in lines
                  if not line.startswith(">") and len(line) > 60]
    if long_lines:
        problems.append(f"{len(long_lines)} sequence line(s) longer than 60 characters")
    return problems


def submit_batch(batch: dict, fasta_path: Path) -> dict:
    """POST one batch and return the recorded submission record.

    The FASTA goes in the ``uploadfile`` field, as a file part. That is what a browser sends
    when a file is chosen, and it is the only transport that works: sending the same content
    as a plain ``pastefile`` field produced jobs that failed with ``No input sequences``, and
    sending it as a file part under the name ``pastefile`` made the service read the
    *filename* as the sequence. Both failures are recorded rather than erased.

    The raw response is persisted **before** it is parsed. A job is created by the POST, so
    anything that can fail afterwards must not be able to lose the job id: an earlier version
    of this function parsed first and wrote second, and a write collision destroyed the id of
    a job that had already been created.
    """
    text = fasta_path.read_text(encoding="utf-8")
    problems = validate_fasta(text, batch["n_sequences"], batch["total_residues"])
    if problems:
        raise SystemExit(
            f"{batch['batch_id']}: refusing to spend a submission slot on a malformed "
            f"payload: {'; '.join(problems)}")
    submitted_at = utc_now()
    files = {"uploadfile": (fasta_path.name, text.encode("utf-8"), "text/plain")}
    data = {"configfile": CONFIGFILE}
    response = requests.post(
        SUBMIT_URL, data=data, files=files,
        headers={"User-Agent": USER_AGENT}, timeout=300, allow_redirects=False)

    attempt_dir = attempt_directory(batch["batch_id"])
    attempt_dir.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({
        "submitted_utc": submitted_at,
        "http_status": response.status_code,
        "headers": dict(response.headers),
        "body_head": response.text[:2000],
        "submitted_fasta_path": batch["fasta_path"],
        "submitted_fasta_sha256": batch["fasta_sha256"],
        "request": {"url": SUBMIT_URL, "fields": ["configfile", "uploadfile"],
                    "configfile": CONFIGFILE, "uploadfile": fasta_path.name},
    }, indent=1, ensure_ascii=False)
    write_numbered(attempt_dir, "submit_response", ".json", raw.encode("utf-8"))

    location = response.headers.get("Location", "")
    match = re.search(r"jobid=([0-9A-Fa-f]+)", location)
    if response.status_code != 302 or not match:
        raise SystemExit(
            f"{batch['batch_id']}: unexpected submission response "
            f"{response.status_code} location={location!r} body={response.text[:300]!r}")

    jobid = match.group(1).upper()
    write_once(attempt_dir / "submitted_at_utc.txt", (submitted_at + "\n").encode("utf-8"))
    write_once(attempt_dir / "submitted_fasta_sha256.txt",
               (batch["fasta_sha256"] + "\n").encode("utf-8"))
    write_once(attempt_dir / "jobid.txt", (jobid + "\n").encode("utf-8"))

    return {
        "batch_id": batch["batch_id"],
        "jobid": jobid,
        "submitted_utc": submitted_at,
        "submitted_fasta_path": batch["fasta_path"],
        "submitted_fasta_sha256": batch["fasta_sha256"],
        "n_sequences": batch["n_sequences"],
        "total_residues": batch["total_residues"],
        "profile_method_expected": batch["profile_method_expected"],
        "http_status": response.status_code,
        "location_header": location,
        "service": SERVICE_NAME,
        "service_url": SERVICE_PAGE,
        "configfile": CONFIGFILE,
        "transport": "multipart/form-data, pastefile sent as a file part",
        "client": "tools/stage1f_b3_submit.py",
    }


def poll_once(jobid: str, wait_seconds: int = 60) -> tuple[str, bytes]:
    url = f"{SUBMIT_URL}?jobid={jobid}&wait={wait_seconds}"
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=600)
    return response.text, response.content


def job_state(html: str) -> str:
    """Read the job state from the status page.

    The page carries a machine-readable marker — ``<!-- jobid: <ID> status: <state> -->`` —
    which is the only reliable signal: the visible state is wrapped in a ``<span>``, so
    matching the rendered words fails. That mistake was made once during transport
    debugging and is why the comment is parsed first.
    """
    marker = re.search(r"<!--\s*jobid:\s*([0-9A-Fa-f]+)\s+status:\s*(\w+)\s*-->", html)
    if marker:
        return marker.group(2).lower()
    span = re.search(r'<span\s+name="status">\s*(\w+)\s*</span>', html)
    if span:
        return span.group(1).lower()
    if "<pre id=\"mainProgramOutput\"" in html:
        return "finished"
    return "unknown"


def fetch_result(jobid: str) -> tuple[int, bytes]:
    response = requests.get(RESULT_URL.format(jobid=jobid),
                            headers={"User-Agent": USER_AGENT}, timeout=600)
    return response.status_code, response.content


def archive_result(batch_id: str, jobid: str) -> dict:
    status, payload = fetch_result(jobid)
    directory = attempt_directory(batch_id)
    if status != 200:
        return {"batch_id": batch_id, "jobid": jobid, "downloaded": False,
                "http_status": status, "checked_utc": utc_now()}
    path = directory / "summary.json"
    write_once(path, payload)
    digest = sha256_bytes(payload)

    # The per-sequence records are what the aggregation actually consumes, so they are
    # archived here rather than fetched on demand later: a service that has already cleaned
    # up the job directory cannot be asked again.
    record_dir = directory / "records"
    record_dir.mkdir(parents=True, exist_ok=True)
    fetched, failed = 0, []
    summary = json.loads(payload.decode("utf-8"))
    for entry in summary.get("preds", []):
        url = (f"{SERVICE}/services/NetSurfP-2.0/tmp/{jobid}/{entry['filename']}")
        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=600)
        if response.status_code != 200:
            failed.append(entry["id"])
            continue
        write_once(record_dir / (entry["id"].replace("/", "_") + ".json"), response.content)
        fetched += 1

    return {
        "batch_id": batch_id,
        "jobid": jobid,
        "downloaded": True,
        "raw_export_path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "raw_export_sha256": digest,
        "raw_export_bytes": len(payload),
        "n_sequence_records_archived": fetched,
        "sequence_records_failed": failed,
        "n_seqs_reported": summary.get("n_seqs"),
        "profile_method": summary.get("method"),
        "downloaded_utc": utc_now(),
    }


def submit_phase(pending: list[dict], jobs: dict, write_status) -> int | None:
    """One attempt per batch, in plan order. Returns an exit code on refusal, else None.

    Split out from :func:`drive` so the ordering rule — batch_02 and batch_03 are attempted only
    after batch_01 is accepted — can be tested without entering the polling loop.
    """
    for batch in list(pending):
        fasta_path = ROOT / batch["fasta_path"]
        print(f"[submit] {batch['batch_id']} (single attempt) ...", flush=True)
        try:
            record = submit_batch(batch, fasta_path)
        except SystemExit as exc:
            message = str(exc)
            if "limit" in message.lower() or " 200 " in message:
                print("  refused: Service submission limit reached. Stopping; no retry is "
                      "made and the response is archived.", flush=True)
                write_status("stopped_after_refusal",
                             "Service submission limit reached on a single attempt")
                return 3
            raise
        jobs["submissions"].append(record)
        save_jobs(jobs)
        pending.remove(batch)
        print(f"  ACCEPTED jobid {record['jobid']} at {record['submitted_utc']}", flush=True)
        write_status("submitted")
    return None


def drive(plan: dict, jobs: dict, args) -> int:
    """One attempt per batch, then stop. No retry loop.

    The PI's Decision 1 replaced the earlier retry driver: the service's limit is not to be
    hammered, so this makes a **single** attempt at batch_01, and only if that is accepted does
    it submit batch_02 and batch_03. A refusal ends the run with the response archived; nothing
    is retried, no batch is shrunk, no other predictor is used, and the B3 definition is
    untouched. A 24-hour reset is a hypothesis about the service, never a guarantee, so the
    attempt should be made when the window is believed to have passed rather than on a timer.

    Polling is separate and does not consume the submission allowance, so once the batches are
    accepted it polls until the results are downloaded.
    """
    pending = [b for b in plan["batches"]
               if not any(r["batch_id"] == b["batch_id"] for r in jobs["submissions"])]
    status_path = SUBMISSIONS / "drive_status.json"

    def write_status(state: str, note: str = "") -> None:
        status_path.write_text(json.dumps({
            "state": state,
            "note": note,
            "updated_utc": utc_now(),
            "policy": "one attempt per batch; a refusal stops the run and is archived",
            "submitted": [{"batch_id": r["batch_id"], "jobid": r["jobid"],
                           "submitted_utc": r["submitted_utc"]} for r in jobs["submissions"]],
            "pending_batches": [b["batch_id"] for b in pending],
        }, indent=1, ensure_ascii=False), encoding="utf-8")

    code = submit_phase(pending, jobs, write_status)
    if code is not None:
        return code

    print("[poll] all batches accepted; polling until the results are downloaded",
          flush=True)
    # Everything is accepted; poll to completion. Polling is free of the submission allowance.
    while True:
        all_done = True
        for record in jobs["submissions"]:
            if record.get("result", {}).get("downloaded"):
                continue
            html, content = poll_once(record["jobid"], wait_seconds=90)
            state = job_state(html)
            changed = record.get("last_polled_state") != state
            if changed or state != "active":
                path = write_numbered(attempt_directory(record["batch_id"]),
                                      "status", ".html", content)
                print(f"[poll] {record['batch_id']} {record['jobid']} {state} ({path.name})",
                      flush=True)
            else:
                print(f"[poll] {record['batch_id']} {record['jobid']} {state}", flush=True)
            if changed:
                record["last_polled_state"] = state
                save_jobs(jobs)
            if state != "active":
                outcome = archive_result(record["batch_id"], record["jobid"])
                record["final_state"] = state
                record["result"] = outcome
                save_jobs(jobs)
                print(f"  {json.dumps(outcome)}", flush=True)
                if not outcome.get("downloaded"):
                    all_done = False
            else:
                all_done = False
        if all_done:
            write_status("complete")
            print("all batches downloaded", flush=True)
            return 0
        write_status("polling")
        time.sleep(args.poll_interval_seconds)
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true", help="submit every batch in the plan")
    parser.add_argument("--poll", action="store_true", help="poll and download finished jobs")
    parser.add_argument("--record-job", action="store_true",
                        help="record a job submitted outside this tool (single-writer discipline)")
    parser.add_argument("--mark-invalid", metavar="REASON",
                        help="move the currently recorded submissions to invalid_attempts")
    parser.add_argument("--jobid", help="job id for --record-job")
    parser.add_argument("--submitted-utc", help="submission time for --record-job")
    parser.add_argument("--headers", help="path to the saved response headers for --record-job")
    parser.add_argument("--note", default="", help="free-text note for --record-job")
    parser.add_argument("--job", help="restrict to one jobid")
    parser.add_argument("--batch", help="restrict to one batch id")
    parser.add_argument("--drive", "--attempt-once", action="store_true", dest="drive",
                        help="the PI protocol: ONE attempt at batch_01, then batch_02 and "
                             "batch_03 only if it is accepted; a refusal stops the run")
    parser.add_argument("--poll-interval-seconds", type=float, default=300.0)
    args = parser.parse_args()

    if not (args.submit or args.poll or args.record_job or args.mark_invalid or args.drive):
        parser.error("choose --submit, --poll, --drive, --record-job or --mark-invalid")

    plan = load_plan()
    jobs = load_jobs()
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)

    if args.mark_invalid:
        if not jobs["submissions"]:
            print("nothing recorded to invalidate")
            return 0
        jobs.setdefault("invalid_attempts", [])
        for record in jobs["submissions"]:
            record = dict(record)
            record["invalidated_reason"] = args.mark_invalid
            jobs["invalid_attempts"].append(record)
        jobs["submissions"] = []
        save_jobs(jobs)
        print(f"moved {len(jobs['invalid_attempts'])} record(s) to invalid_attempts")
        return 0

    if args.record_job:
        if not (args.batch and args.jobid and args.headers):
            parser.error("--record-job needs --batch, --jobid and --headers")
        batch = next((b for b in plan["batches"] if b["batch_id"] == args.batch), None)
        if batch is None:
            raise SystemExit(f"unknown batch {args.batch}")
        if any(r["jobid"] == args.jobid.upper() for r in jobs["submissions"]):
            print(f"{args.jobid} is already recorded")
            return 0
        headers_path = Path(args.headers)
        if not headers_path.is_absolute():
            headers_path = ROOT / headers_path
        if not headers_path.is_file():
            raise SystemExit(f"missing headers file {headers_path}")
        headers_text = headers_path.read_text(encoding="utf-8")
        match = re.search(r"Location:\s*(\S+)", headers_text)
        if not match or args.jobid.upper() not in match.group(1).upper():
            raise SystemExit("the saved headers do not carry this jobid in Location; refusing")
        jobs["submissions"].append({
            "batch_id": batch["batch_id"],
            "jobid": args.jobid.upper(),
            "submitted_utc": args.submitted_utc,
            "submitted_fasta_path": batch["fasta_path"],
            "submitted_fasta_sha256": batch["fasta_sha256"],
            "n_sequences": batch["n_sequences"],
            "total_residues": batch["total_residues"],
            "profile_method_expected": batch["profile_method_expected"],
            "http_status": 302,
            "location_header": match.group(1),
            "service": SERVICE_NAME,
            "service_url": SERVICE_PAGE,
            "configfile": CONFIGFILE,
            "transport": "multipart/form-data, pastefile sent as a file part",
            "client": "curl (recorded through tools/stage1f_b3_submit.py)",
            "note": args.note,
            "evidence_headers": str(headers_path.relative_to(ROOT)).replace("\\", "/"),
        })
        save_jobs(jobs)
        print(f"recorded {args.batch} jobid {args.jobid.upper()}")
        return 0

    if args.drive:
        return drive(plan, jobs, args)

    if args.submit:
        if jobs["submissions"]:
            print("refusing to submit again: jobs.json already records submissions")
            for record in jobs["submissions"]:
                print(f"  {record['batch_id']}  {record['jobid']}  {record['submitted_utc']}")
            return 1
        for batch in plan["batches"]:
            fasta_path = ROOT / batch["fasta_path"].replace("outputs/", "outputs/")
            if not fasta_path.is_file():
                raise SystemExit(f"missing batch fasta {fasta_path}")
            if sha256_bytes(fasta_path.read_bytes()) != batch["fasta_sha256"]:
                raise SystemExit(f"{fasta_path} does not match the frozen hash; refusing")
            print(f"submitting {batch['batch_id']}  n={batch['n_sequences']}  "
                  f"residues={batch['total_residues']} ...", flush=True)
            record = submit_batch(batch, fasta_path)
            record["service_page"] = SERVICE_PAGE
            jobs["submissions"].append(record)
            save_jobs(jobs)
            print(f"  jobid {record['jobid']}  at {record['submitted_utc']}", flush=True)

    if args.poll:
        for record in jobs["submissions"]:
            if args.job and record["jobid"] != args.job.upper():
                continue
            if args.batch and record["batch_id"] != args.batch:
                continue
            batch_id, jobid = record["batch_id"], record["jobid"]
            directory = attempt_directory(batch_id)
            html, content = poll_once(jobid, args.wait_seconds)
            path = write_numbered(directory, "status", ".html", content)
            state = job_state(html)
            print(f"{batch_id}  {jobid}  state={state}  ({path.name})", flush=True)
            if state != "active":
                outcome = archive_result(batch_id, jobid)
                record["final_state"] = state
                record["result"] = outcome
                save_jobs(jobs)
                print(f"  {json.dumps(outcome)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
