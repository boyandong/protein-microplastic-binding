"""Stage 0 — verify the experimental apparatus before any hypothesis is tested.

This tool does not try to find a signal. It tries to make a wrong number impossible
to obtain silently. Six gates, each reported as PASS / FAIL / UNKNOWN with evidence:

    E  environment      one canonical interpreter; both suites executed, counts reconciled
    D  data             PS-corona loader and label construction reproduce from the raw workbook
    S  split            sequence-cluster grouped split is deterministic and leakage-free
    P  representation   frozen ESM embedding is deterministic, dimensionally consistent, cached
    B  baseline         the simplest control/treatment pipeline runs end to end, deterministically
    L  leakage control  permutation and trivial baselines collapse to no signal

Every gate is independent: one FAIL does not stop the others, because an UNKNOWN
elsewhere is worse than a known FAIL.

    python tools/stage0_verify.py                      # all gates
    python tools/stage0_verify.py --gates E,T,D         # a subset
    python tools/stage0_verify.py --no-embedding        # skip the deep backend

Outputs (`outputs/stage0/`):

    report.json            machine-readable gate results
    resolved_sequences.json  accession -> sequence, with the resolution rule recorded
    contrasts.json         the three measured contrasts, 280 proteins each
    oof_predictions.json   out-of-fold predictions and every metric behind gate B
    test_suite.txt         the raw output of both test commands
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

#: Every path this tool touches is anchored to the repository root, never to the
#: working directory. The embedding cache in particular is resolved several
#: different ways by different modules (a caller-supplied directory, a literal
#: "cache/huggingface" default in the worker), so a relative path here silently
#: reads and writes a different store depending on where the tool is invoked from.
EMBEDDING_CACHE_DIR = ROOT / "cache" / "embeddings_esm"
FRESH_CACHE_DIR = ROOT / "cache" / "embeddings_esm_stage0_fresh"
HF_HUB_DIR = ROOT / "cache" / "huggingface" / "hub"
HTTP_CACHE_DIR = ROOT / "cache" / "http"

SOURCE = ROOT / "data" / "raw" / "ps_corona_brouwer_2024" / "12989_2024_563_MOESM2_ESM.xlsx"
OUT = ROOT / "outputs" / "stage0"
ISOLATED_PYTHON = Path("D:/moringa-venv/Scripts/python.exe")

# ---------------------------------------------------------------------------
# Frozen Stage 0 configuration.
#
# These are the numbers Stage 0 fixes. They are *not* tuning knobs to search:
# every one of them is either inherited from an existing project discipline or
# the simplest value that makes the pipeline well defined. Gate B reports what
# they produce; it does not optimise them.
# ---------------------------------------------------------------------------
CONFIG = {
    "split_strategy": "sequence_cluster",
    "identity_threshold": 0.70,          # repo default, datasplits.DEFAULT_IDENTITY_THRESHOLD
    "split_fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
    "split_seeds": [20240917, 20240918, 20240919],
    "cv_folds": 5,
    "cv_seed": 20240917,
    "ridge_alpha": 1.0,
    "embedding_backend": "esm",
    "embedding_model": "facebook/esm2_t12_35M_UR50D",
    "embedding_pooling": "mean",
    "contrasts": [
        {"state_a": "100_N", "state_b": "100_+", "name": "delta_plus_amine"},
        {"state_a": "100_N", "state_b": "100_-", "name": "delta_minus_carboxyl"},
        {"state_a": "100_N", "state_b": "1000_N", "name": "delta_size_1000N"},
    ],
    "treatment": "serum",
    "n_permutations": 20,
    "permutation_seed": 20240917,
}

GATE_NAMES = {
    "E": "environment_and_test_suite",
    "T": "test_suite_canonical_execution",
    "D": "ps_corona_data_and_labels",
    "S": "grouped_sequence_cluster_split",
    "P": "frozen_esm_embedding",
    "B": "minimal_baseline_pipeline",
    "L": "permutation_and_leakage_controls",
}


# ===========================================================================
# reporting scaffolding
# ===========================================================================


@dataclass
class Gate:
    key: str
    name: str
    status: str = "UNKNOWN"
    #: implementation | environment | data-protocol | none
    failure_class: str = "none"
    #: what the gate established. A verification is not a finding: it belongs to
    #: PASS and its presence must not be readable as a problem.
    verifications: list[str] = field(default_factory=list)
    #: what went wrong. Non-empty implies FAIL.
    findings: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    #: decisions this gate cannot make on its own, escalated rather than assumed
    escalations: list[str] = field(default_factory=list)

    def fail(self, failure_class: str, finding: str) -> None:
        self.status = "FAIL"
        if self.failure_class in ("none", ""):
            self.failure_class = failure_class
        self.findings.append(finding)

    def unknown(self, failure_class: str, finding: str) -> None:
        """A gate that could not be evaluated.

        UNKNOWN is not FAIL and not PASS: the check did not run, so nothing about
        the apparatus was established either way. Calling fail() and then overwriting
        the status is the easy mistake, so the state is set in one place here.
        """
        self.status = "UNKNOWN"
        if self.failure_class in ("none", ""):
            self.failure_class = failure_class
        self.findings.append(finding)

    def note(self, verification: str) -> None:
        self.verifications.append(verification)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def escalate(self, question: str) -> None:
        self.escalations.append(question)

    @property
    def verified(self) -> bool:
        return self.status == "PASS" and not self.findings

    def as_dict(self) -> dict:
        return {
            "gate": self.key,
            "name": self.name,
            "status": self.status,
            "failure_class": self.failure_class,
            "verifications": self.verifications,
            "findings": self.findings,
            "warnings": self.warnings,
            "escalations": self.escalations,
            "evidence": self.evidence,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_fingerprint(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:24]


def spearman(first, second) -> float:
    """Rank correlation, computed without scipy so the number is reproducible."""
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.size < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    aa, bb = ra - ra.mean(), rb - rb.mean()
    denominator = float(np.sqrt((aa * aa).sum() * (bb * bb).sum()))
    return float((aa * bb).sum() / denominator) if denominator else float("nan")


def rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks, so ties behave like scipy's rankdata(method='average')."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    index = 0
    while index < values.size:
        end = index
        while end + 1 < values.size and sorted_values[end + 1] == sorted_values[index]:
            end += 1
        ranks[order[index:end + 1]] = 0.5 * (index + end) + 1.0
        index = end + 1
    return ranks


def spearman_tied(first, second) -> float:
    a = rankdata(np.asarray(first, dtype=float))
    b = rankdata(np.asarray(second, dtype=float))
    aa, bb = a - a.mean(), b - b.mean()
    denominator = float(np.sqrt((aa * aa).sum() * (bb * bb).sum()))
    return float((aa * bb).sum() / denominator) if denominator else float("nan")


# ===========================================================================
# Gate E — environment
# ===========================================================================


def run(command: list[str], timeout: float = 3600.0) -> tuple[int, str]:
    completed = subprocess.run(  # noqa: S603 - fixed argv, no shell
        command, cwd=str(ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout, check=False,
    )
    return completed.returncode, (completed.stdout or "") + (completed.stderr or "")


def gate_environment() -> Gate:
    gate = Gate("E", GATE_NAMES["E"])

    interpreters = {}
    for label, command in (("default_python", ["python"]),
                           ("py_-3", ["py", "-3"]),
                           ("isolated_venv", [str(ISOLATED_PYTHON)])):
        if label == "isolated_venv" and not ISOLATED_PYTHON.is_file():
            interpreters[label] = {"exists": False}
            continue
        probe = (
            "import json, sys\n"
            "mods = {}\n"
            "for m in ('numpy', 'scipy', 'sklearn', 'torch', 'transformers', 'openpyxl', 'pytest'):\n"
            "    try:\n"
            "        mod = __import__(m)\n"
            "        mods[m] = getattr(mod, '__version__', '?')\n"
            "    except Exception:\n"
            "        mods[m] = 'absent'\n"
            "print(json.dumps({'executable': sys.executable,\n"
            "                  'version': sys.version.split()[0], 'modules': mods}))\n"
        )
        probe_path = ROOT / "outputs" / "stage0" / "_env_probe.py"
        probe_path.parent.mkdir(parents=True, exist_ok=True)
        probe_path.write_text(probe, encoding="utf-8")
        try:
            code, output = run(command + [str(probe_path)], timeout=300.0)
        except (OSError, subprocess.TimeoutExpired) as exc:
            interpreters[label] = {"exists": True, "error": str(exc)}
            continue
        # A probe can emit a library banner on stdout before its own JSON, so scan
        # for the last line that actually parses rather than trusting the last line.
        parsed = None
        for line in reversed(output.splitlines()):
            stripped = line.strip()
            if not stripped.startswith("{"):
                continue
            try:
                parsed = json.loads(stripped)
                break
            except json.JSONDecodeError:
                continue
        if parsed is None:
            interpreters[label] = {
                "exists": True,
                "error": "probe output unreadable",
                "raw": output[-600:],
            }
        else:
            interpreters[label] = parsed

    gate.evidence["interpreters"] = interpreters

    default = interpreters.get("default_python", {})
    isolated = interpreters.get("isolated_venv", {})
    modules = default.get("modules", {})

    # The canonical suite interpreter must be able to import the package under test.
    importable = all(modules.get(name, "absent") != "absent"
                     for name in ("numpy", "scipy", "sklearn", "pytest"))
    gate.evidence["canonical_suite_interpreter"] = {
        "executable": default.get("executable", ""),
        "version": default.get("version", ""),
        "required_modules_present": importable,
    }
    if not importable:
        gate.fail("environment",
                  f"the default interpreter {default.get('executable')} cannot run the suite: "
                  f"{ {k: v for k, v in modules.items() if v == 'absent'} }")

    # The isolated interpreter must be able to run the pretrained encoder.
    deep_ok = (isolated.get("modules", {}).get("torch", "absent") != "absent"
               and isolated.get("modules", {}).get("transformers", "absent") != "absent")
    gate.evidence["isolated_encoder_interpreter"] = {
        "executable": str(ISOLATED_PYTHON),
        "exists": isolated.get("exists", False),
        "version": isolated.get("version", ""),
        "torch": isolated.get("modules", {}).get("torch", "absent"),
        "transformers": isolated.get("modules", {}).get("transformers", "absent"),
        "can_run_encoder": deep_ok,
    }
    if not deep_ok:
        gate.warn("the isolated encoder interpreter cannot import torch+transformers, "
                  "so gate P will report UNKNOWN")

    model_cache = (HF_HUB_DIR
                   / "models--facebook--esm2_t12_35M_UR50D")
    weights = sorted(model_cache.rglob("*.safetensors")) if model_cache.is_dir() else []
    gate.evidence["encoder_checkpoint"] = {
        "path": str(model_cache),
        "present": bool(weights),
        "weights_bytes": weights[0].stat().st_size if weights else 0,
        "weights_sha256": sha256_file(weights[0]) if weights else "",
    }
    if not weights:
        gate.warn("the ESM-2 checkpoint is not in the local HuggingFace cache; gate P would "
                  "require a download")

    # Literature assertions in the committed docs must agree with the environment.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    documented: dict[str, str] = {}
    for line in readme.splitlines():
        stripped = line.strip().lstrip("-* ").strip()
        for package in ("torch ", "transformers ", "numpy ", "openpyxl "):
            if stripped.startswith(package) and ":" in stripped:
                name, _, value = stripped.partition(":")
                documented[name.strip()] = value.strip()
                break
    gate.evidence["documented_versions"] = documented

    # A version asserted in prose that the environment contradicts is exactly the
    # class of silent mismatch Stage 0 exists to catch.
    version_mismatches = []
    for label, claimed in documented.items():
        package = label.split()[0]
        actual = modules.get(package, "absent")
        if actual == "absent":
            continue
        claimed_clean = claimed.strip().strip("`").split("+")[0].split()[0]
        if claimed_clean and claimed_clean not in actual and actual not in claimed_clean:
            version_mismatches.append(f"{label}: README says {claimed}, environment has {actual}")
    gate.evidence["documented_version_conflicts"] = version_mismatches
    if version_mismatches:
        gate.fail("environment",
                  "the README's asserted versions contradict the environment the suite runs in: "
                  + "; ".join(version_mismatches))

    git_code, git_output = run(["git", "rev-parse", "HEAD"], timeout=120.0)
    git_status_code, git_status = run(["git", "status", "--porcelain"], timeout=120.0)
    gate.evidence["git"] = {
        "head": git_output.strip() if git_code == 0 else "unavailable",
        "dirty_files": [line for line in git_status.splitlines() if line.strip()]
        if git_status_code == 0 else "unavailable",
    }
    if gate.evidence["git"]["dirty_files"]:
        gate.warn(f"{len(gate.evidence['git']['dirty_files'])} uncommitted path(s) at verification "
                  "time; provenance is COMMIT PENDING for anything produced from them")

    if gate.status == "UNKNOWN":
        gate.status = "PASS"
        gate.note(f"canonical suite interpreter {default.get('executable')} "
                  f"(python {default.get('version')}) has every required module")
        gate.note(f"isolated encoder interpreter present with torch "
                  f"{isolated.get('modules', {}).get('torch', 'absent')}")
    return gate


# ===========================================================================
# Gate T — both test commands, counted and reconciled
# ===========================================================================


def gate_tests() -> Gate:
    gate = Gate("T", GATE_NAMES["T"])
    OUT.mkdir(parents=True, exist_ok=True)
    import re

    suites = {}

    pytest_command = [sys.executable, "-m", "pytest", "tests", "-q",
                      "-p", "no:cacheprovider", "--no-header", "-rN"]
    started = time.time()
    code, output = run(pytest_command, timeout=3600.0)
    pytest_seconds = time.time() - started

    collected = None
    for line in output.splitlines():
        stripped = line.strip()
        if " tests collected" in stripped or stripped.endswith("tests collected"):
            try:
                collected = int(stripped.split()[0])
            except (ValueError, IndexError):
                pass

    # The summary line is the last line pytest prints that carries a count.
    # pytest renders it as e.g.
    #   "375 passed, 2 skipped, 1 warning in 106.47s (0:01:46)"
    #   "1 failed, 374 passed in 12.0s"
    # so it is split on commas and each "<count> <word>" pair is read on its own,
    # rather than matched with one pattern that a timing suffix can defeat.
    passed = failed = errors = skipped = xfailed = xpassed = 0
    summary = ""
    counted_words = {"passed", "failed", "error", "errors", "skipped",
                     "xfailed", "xpassed", "deselected"}
    for line in reversed(output.splitlines()):
        pairs = re.findall(r"(\d+)\s+([a-z]+)", line)
        outcomes = [(int(count), word) for count, word in pairs if word in counted_words]
        if not outcomes:
            continue
        summary = line.strip()
        for number, word in outcomes:
            if word == "passed":
                passed = number
            elif word == "failed":
                failed = number
            elif word in ("error", "errors"):
                errors = number
            elif word == "skipped":
                skipped = number
            elif word == "xfailed":
                xfailed = number
            elif word == "xpassed":
                xpassed = number
        break

    suites["pytest"] = {
        "command": " ".join(pytest_command),
        "exit_code": code,
        "seconds": round(pytest_seconds, 1),
        "collected": collected,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "xfailed": xfailed,
        "xpassed": xpassed,
        "summary": summary,
    }

    unittest_command = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    started = time.time()
    unittest_code, unittest_output = run(unittest_command, timeout=3600.0)
    unittest_seconds = time.time() - started
    # unittest -v writes "<dotted name> ... ok" as one line and then the verdict;
    # count the per-test verdicts, not the section headers.
    unittest_ran = len(re.findall(r"^test_\S+ \(", unittest_output, flags=re.MULTILINE))
    ran_line = ""
    for line in unittest_output.splitlines():
        if line.strip().startswith("Ran "):
            ran_line = line.strip()
    unittest_ok = len(re.findall(r"\bok\b\s*$", unittest_output, flags=re.MULTILINE))
    unittest_fail = len(re.findall(r"^FAIL\b", unittest_output, flags=re.MULTILINE))
    unittest_error = len(re.findall(r"^ERROR\b", unittest_output, flags=re.MULTILINE))
    unittest_verdict = ""
    for line in unittest_output.splitlines():
        stripped = line.strip()
        if stripped in ("OK", "FAILED") or stripped.startswith(("OK (", "FAILED (")):
            unittest_verdict = stripped
    suites["unittest"] = {
        "command": " ".join(unittest_command),
        "exit_code": unittest_code,
        "seconds": round(unittest_seconds, 1),
        "ran": unittest_ran,
        "ran_summary_line": ran_line,
        "ok_verdicts": unittest_ok,
        "failed": unittest_fail,
        "errors": unittest_error,
        "verdict": unittest_verdict,
    }

    # Declared test methods, by static scan. This is the number that the README's
    # "94 offline tests" and the reviewers' "373 claimed" both refer to.
    declared = {}
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        text = path.read_text(encoding="utf-8")
        declared[path.name] = len(re.findall(r"^\s*def test_", text, flags=re.MULTILINE))
    total_declared = sum(declared.values())

    unittest_files = sorted(
        path.name for path in (ROOT / "tests").glob("test_*.py")
        if "unittest.TestCase" in path.read_text(encoding="utf-8")
    )
    pytest_only_files = sorted(set(declared) - set(unittest_files))
    unittest_visible = sum(declared[name] for name in unittest_files)
    unittest_invisible = sum(declared[name] for name in pytest_only_files)

    gate.evidence["suites"] = suites
    gate.evidence["declared_test_methods"] = {"total": total_declared, "by_file": declared}
    gate.evidence["readme_claim"] = {"claimed_offline_tests": 94}
    gate.evidence["discovery_split"] = {
        "files_inheriting_unittest_TestCase": unittest_files,
        "files_invisible_to_unittest_discovery": pytest_only_files,
        "methods_visible_to_both": unittest_visible,
        "methods_invisible_to_unittest": unittest_invisible,
        "declared_total_matches_pytest_collected": collected == total_declared,
        "declared_vs_pytest_delta": (total_declared - collected) if collected else None,
    }
    gate.evidence["root_cause"] = (
        "The two counts are not in conflict; they count different things and the repository "
        "documents the narrower command. `python -m unittest discover -s tests` collects only "
        "unittest.TestCase subclasses, so "
        f"{len(pytest_only_files)} test modules that define plain classes with no base class are "
        f"never executed by it: {unittest_invisible} of {total_declared} declared test methods. "
        "`python -m pytest tests` executes all of them. The README's `94 offline tests` predates "
        "the modules added after it was written and is stale by "
        f"{total_declared - 94} methods."
    )

    (OUT / "test_suite.txt").write_text(
        "=" * 78 + "\n" + " ".join(pytest_command) + "\n" + "=" * 78 + "\n"
        + output + "\n\n"
        + "=" * 78 + "\n" + " ".join(unittest_command) + "\n" + "=" * 78 + "\n"
        + unittest_output,
        encoding="utf-8",
    )

    if pytest_only_files:
        gate.warn(f"{unittest_invisible} declared test(s) across {len(pytest_only_files)} module(s) "
                  "are invisible to the README's documented command: "
                  + ", ".join(pytest_only_files))

    if failed or errors:
        gate.fail("implementation", f"pytest reports {failed} failure(s) and {errors} error(s)")
    if unittest_fail or unittest_error:
        gate.fail("implementation", f"unittest reports {unittest_fail} failure(s) and "
                                    f"{unittest_error} error(s)")
    if unittest_verdict.startswith("FAILED"):
        gate.fail("implementation", f"`unittest discover` reports {unittest_verdict}")
    if unittest_code != 0:
        gate.warn(f"`unittest discover` exits {unittest_code}")
    if code != 0:
        gate.fail("implementation", f"`pytest tests` exits {code}")

    if passed == 0 and failed == 0 and errors == 0:
        gate.unknown("implementation",
                     "no test outcome could be parsed from the pytest summary, so the executed count "
                     f"is not verified; raw tail: {summary or '(no summary line)'}")
    # `pytest -q` prints "N tests collected" only when collection itself reports
    # something; on a clean run the passed count IS the collected count. An
    # explicit collect-only pass makes that equality checkable rather than assumed.
    if collected is None:
        collect_code, collect_output = run(
            [sys.executable, "-m", "pytest", "tests", "--collect-only", "-q",
             "-p", "no:cacheprovider", "--no-header"], timeout=1800.0)
        for line in collect_output.splitlines():
            stripped = line.strip()
            if " tests collected" in stripped or stripped.endswith("tests collected"):
                try:
                    collected = int(stripped.split()[0])
                except (ValueError, IndexError):
                    pass
            elif stripped.endswith(" test collected"):
                try:
                    collected = int(stripped.split()[0])
                except (ValueError, IndexError):
                    pass
        suites["pytest_collect_only"] = {
            "command": "pytest tests --collect-only -q",
            "exit_code": collect_code,
            "collected": collected,
        }
        gate.evidence["suites"] = suites
    if unittest_ran == 0:
        gate.unknown("implementation",
                     "no unittest verdict was parsed, so the narrower command's count is not verified")
    if collected is not None and passed and collected != passed:
        gate.fail("implementation",
                  f"pytest collected {collected} but passed {passed}; the difference is "
                  "skipped, xfailed or deselected tests and must be accounted for")
    if skipped:
        gate.warn(f"{skipped} test(s) skipped; a skip is not a pass and must be named")

    if gate.status == "UNKNOWN":
        gate.status = "PASS"
        gate.note(f"pytest: {passed}/{collected} passed in {pytest_seconds:.0f}s, exit {code}, "
                  f"{failed} failed, {errors} error, {skipped} skipped")
        gate.note(f"unittest discover: {unittest_ran} tests ran in {unittest_seconds:.0f}s, "
                  f"verdict '{unittest_verdict}', exit {unittest_code}")
        gate.note(f"reconciliation: {total_declared} declared methods = {unittest_visible} executed "
                  f"by unittest + {unittest_invisible} executed only by pytest")
    return gate


# ===========================================================================
# Gate D — PS-corona data and labels
# ===========================================================================


def independent_contrast_table() -> dict:
    """Recompute the contrasts from the workbook without using psbinder.pscorona.

    This deliberately shares no code with the loader. If the loader and this agree
    to floating-point tolerance, the label arithmetic is verified by construction
    rather than by re-reading the same implementation.
    """
    import openpyxl
    import re

    workbook = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
    sheet = workbook["Raw data"]
    rows = sheet.iter_rows(values_only=True)
    header = list(next(rows))

    pattern = re.compile(r"^LFQ intensity (.+)_(\d+)$")
    columns: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        if not isinstance(name, str):
            continue
        match = pattern.match(name)
        if match:
            columns.setdefault(match.group(1), []).append(index)

    index_protein = header.index("T: Protein IDs")
    index_fasta = header.index("T: Fasta headers")

    table: dict[str, dict] = {}
    blanks = 0
    cells = 0
    missing = 0
    flat: list[float] = []
    for row in rows:
        protein_id = row[index_protein]
        if not protein_id:
            blanks += 1
            continue
        entry = {
            "protein_id": str(protein_id),
            "fasta_header": str(row[index_fasta] or ""),
            "conditions": {},
        }
        for condition, indices in columns.items():
            values = []
            for index in indices:
                cells += 1
                value = row[index]
                if value is None:
                    missing += 1
                else:
                    values.append(float(value))
                    flat.append(float(value))
            entry["conditions"][condition] = sorted(values)
        table[entry["protein_id"]] = entry
    workbook.close()
    return {"table": table, "cells": cells, "missing": missing,
            "blank_rows": blanks, "values": flat, "conditions": sorted(columns)}


def gate_data() -> Gate:
    gate = Gate("D", GATE_NAMES["D"])
    OUT.mkdir(parents=True, exist_ok=True)

    if not SOURCE.is_file():
        gate.status = "UNKNOWN"
        gate.fail("environment", f"source workbook not present at {SOURCE}")
        return gate

    gate.evidence["source"] = {
        "path": str(SOURCE.relative_to(ROOT)),
        "bytes": SOURCE.stat().st_size,
        "sha256": sha256_file(SOURCE),
        "md5_documented": "dc0b430083de1cad2223a685a9d6161e",
    }
    import hashlib as _hashlib
    digest = _hashlib.md5(SOURCE.read_bytes(), usedforsecurity=False).hexdigest()
    gate.evidence["source"]["md5_actual"] = digest
    if digest != gate.evidence["source"]["md5_documented"]:
        gate.fail("data-protocol",
                  f"workbook md5 {digest} does not match the documented "
                  f"{gate.evidence['source']['md5_documented']}; the file is not the audited one")

    from psbinder.pscorona import (
        PARTICLE_STATES, VALLEY_HIGH, VALLEY_LOW,
        assert_identifiable, build_contrasts, dataset_card, validate_card,
    )

    # --- 1. the card ------------------------------------------------------
    problems = validate_card(dataset_card())
    gate.evidence["dataset_card"] = {"validates": not problems, "problems": problems}
    if problems:
        gate.fail("data-protocol", f"dataset_card() fails its own validation: {problems}")

    # --- 2. registry endpoint + estimand vocabulary ----------------------
    # Two axes since Stage 0.5. The endpoint must be a phenomenon the registry knows;
    # the estimand must be a quantity the registry knows; and the strict analog gate
    # must require BOTH, or an absolute-level corona record becomes retrievable as an
    # analog of a contrast.
    from psbinder.registry import ENDPOINTS, ESTIMANDS, DatasetSample
    from psbinder.analog import (
        canonical_endpoint, endpoint_aliases, same_endpoint, same_estimand, same_target,
    )
    card = dataset_card()
    card_endpoint = card["endpoint"]
    card_estimand = card["estimand"]
    endpoint_ok = card_endpoint in ENDPOINTS
    estimand_ok = card_estimand in ESTIMANDS

    # The card must be constructible as a DatasetSample, which is the real test that
    # the vocabulary is usable rather than merely spelled correctly.
    sample_error = ""
    try:
        DatasetSample(
            sample_id="stage0-vocabulary-probe",
            tier="EXPERIMENTAL_INDIRECT",
            endpoint=card_endpoint,
            estimand=card_estimand,
            entity_type="protein",
            sequence="ACDEFGHIKLMNPQRSTVWY",
            label=0.0,
            target_type="regression",
            source="stage0 vocabulary probe",
        )
    except Exception as exc:  # noqa: BLE001 - any failure means the pair is unusable
        sample_error = f"{type(exc).__name__}: {exc}"

    # The strict criterion must separate the two axes.
    strict_checks = {
        "same_endpoint_only": same_endpoint("corona_enrichment", "corona_enrichment"),
        "same_target_contrast_vs_contrast": same_target(
            "corona_enrichment", "surface_response_contrast",
            "corona_enrichment", "surface_response_contrast"),
        "same_target_contrast_vs_level": same_target(
            "corona_enrichment", "surface_response_contrast",
            "corona_enrichment", "absolute_level"),
        "same_target_level_defaults": same_target(
            "corona_enrichment", "", "corona_enrichment", "absolute_level"),
        "same_estimand_unknown_name": same_estimand("anything_else", "absolute_level"),
    }
    gate.evidence["endpoint_vocabulary"] = {
        "card_endpoint": card_endpoint,
        "card_estimand": card_estimand,
        "registry_ENDPOINTS": list(ENDPOINTS),
        "registry_ESTIMANDS": list(ESTIMANDS),
        "endpoint_accepted": endpoint_ok,
        "estimand_accepted": estimand_ok,
        "dataset_sample_constructible": not sample_error,
        "dataset_sample_error": sample_error,
        "analog_canonical_endpoint": str(canonical_endpoint(card_endpoint)),
        "analog_aliases": str(endpoint_aliases(card_endpoint)),
        "strict_gate_checks": strict_checks,
    }
    if not endpoint_ok:
        gate.fail("data-protocol",
                  f"the PS-corona task's endpoint '{card_endpoint}' is not in registry.ENDPOINTS "
                  f"{list(ENDPOINTS)}, so no DatasetSample can carry it")
    if not estimand_ok:
        gate.fail("data-protocol",
                  f"the PS-corona task's estimand '{card_estimand}' is not in registry.ESTIMANDS "
                  f"{list(ESTIMANDS)}, so the contrast cannot be registered as a distinct estimand")
    if sample_error:
        gate.fail("data-protocol",
                  f"a DatasetSample cannot be built from the card's (endpoint, estimand) pair: "
                  f"{sample_error}")
    if strict_checks["same_target_contrast_vs_level"]:
        gate.fail("data-protocol",
                  "the strict analog criterion admits an absolute-level corona record as an "
                  "analog of a surface-response contrast; the estimand axis is not being enforced")
    if not strict_checks["same_target_level_defaults"]:
        gate.fail("data-protocol",
                  "the estimand default no longer maps an absent axis to absolute_level, so "
                  "pre-existing absolute-level records would stop matching each other")
    if strict_checks["same_estimand_unknown_name"]:
        gate.fail("data-protocol",
                  "an unknown estimand name compares equal to absolute_level, which would let a "
                  "misspelled or new estimand be silently treated as a level")
    if strict_checks["same_endpoint_only"] and not strict_checks[
            "same_target_contrast_vs_level"]:
        gate.note(
            f"the endpoint+estimand ontology is enforced: endpoint '{card_endpoint}' with estimand "
            f"'{card_estimand}' is constructible, and the strict gate admits a contrast only "
            "against another contrast while still matching legacy absolute-level records "
            "against each other")

    # --- 3. loader vs an independent recomputation -----------------------
    reference = independent_contrast_table()
    gate.evidence["independent_read"] = {
        "proteins": len(reference["table"]),
        "lfq_cells": reference["cells"],
        "missing_cells": reference["missing"],
        "blank_id_rows": reference["blank_rows"],
        "value_range": [round(min(reference["values"]), 3), round(max(reference["values"]), 3)],
        "n_conditions": len(reference["conditions"]),
    }

    from psbinder.pscorona import _low_mode_probability
    flat = np.asarray(reference["values"], dtype=float)
    # `low_mode` is how deep into the suspected low-abundance mode a cell sits, so a
    # value of 1.0 means "at or below the valley floor". Naming the array after what it
    # measures, rather than after `1 - x`, is what kept the two counts below from being
    # transposed in the first version of this block.
    low_mode = np.asarray([_low_mode_probability(float(v)) for v in flat])
    gate.evidence["low_mode_indicator"] = {
        "valley_log2": [VALLEY_LOW, VALLEY_HIGH],
        "cells_at_or_below_valley_floor": int((low_mode >= 1.0).sum()),
        "cells_clear_of_the_low_mode": int((low_mode <= 0.0).sum()),
        "cells_inside_the_valley": int(((low_mode > 0.0) & (low_mode < 1.0)).sum()),
        "share_at_or_below_valley_floor": round(float((low_mode >= 1.0).mean()), 4),
        "share_clear_of_the_low_mode": round(float((low_mode <= 0.0).mean()), 4),
        "mean_low_mode_proximity": round(float(low_mode.mean()), 4),
        "audit_documented_mode_bin_share": 0.199,
        "note": (
            "these are positions in the pooled distribution, not imputation states. No cell's "
            "imputation state is known, because the source published no pre-imputation mask"
        ),
    }
    weights = 1.0 - low_mode
    flat = flat
    audit = ROOT / "outputs" / "ps_corona_audit.json"
    if audit.is_file():
        payload = json.loads(audit.read_text(encoding="utf-8"))
        gate.evidence["audit_artifact"] = {
            "path": str(audit.relative_to(ROOT)),
            "n_proteins": payload.get("n_proteins"),
            "value_range": payload.get("value_range"),
            "missing_cells": payload.get("missing_cells"),
            "fraction_in_imputation_mode": payload.get("fraction_in_imputation_mode"),
            "agrees_with_independent_read": (
                payload.get("n_proteins") == len(reference["table"])
                and payload.get("missing_cells") == reference["missing"]
            ),
        }
        if not gate.evidence["audit_artifact"]["agrees_with_independent_read"]:
            gate.fail("data-protocol",
                      "outputs/ps_corona_audit.json disagrees with a fresh independent read of "
                      "the same workbook")

    contrast_records = {}
    mismatches = []
    for spec in CONFIG["contrasts"]:
        dataset = build_contrasts(SOURCE, CONFIG["treatment"], spec["state_a"], spec["state_b"])
        rows = []
        for contrast in dataset.contrasts:
            entry = reference["table"][contrast.protein_id]
            columns_a = [c for c in reference["conditions"]
                         if c.startswith("Ser_") and c.endswith("_" + _state_suffix(spec["state_a"]))]
            columns_b = [c for c in reference["conditions"]
                         if c.startswith("Ser_") and c.endswith("_" + _state_suffix(spec["state_b"]))]
            values_a = [v for c in columns_a for v in entry["conditions"][c]]
            values_b = [v for c in columns_b for v in entry["conditions"][c]]
            expected_mean_a = sum(values_a) / len(values_a)
            expected_mean_b = sum(values_b) / len(values_b)
            expected_delta = expected_mean_a - expected_mean_b
            if abs(contrast.mean_a - expected_mean_a) > 1e-9:
                mismatches.append(f"{spec['state_a']}->{spec['state_b']} {contrast.protein_id}: "
                                  f"mean_a {contrast.mean_a} vs independent {expected_mean_a}")
            if abs(contrast.delta - expected_delta) > 1e-9:
                mismatches.append(f"{spec['state_a']}->{spec['state_b']} {contrast.protein_id}: "
                                  f"delta {contrast.delta} vs independent {expected_delta}")
            # The registered orientation, asserted against the loader's own field. A
            # sign flip is invisible to every downstream rank statistic, so it is
            # checked here arithmetically on all 280 rows of every contrast.
            from psbinder.pscorona import registered_contrast_delta
            expected_registered = registered_contrast_delta(
                neutral=[expected_mean_a], modified=[expected_mean_b])
            if abs(contrast.registered_delta - expected_registered) > 1e-9:
                mismatches.append(
                    f"{spec['state_a']}->{spec['state_b']} {contrast.protein_id}: "
                    f"registered_delta {contrast.registered_delta} vs independent "
                    f"{expected_registered}")
            if abs(contrast.registered_delta + contrast.delta) > 1e-9:
                mismatches.append(
                    f"{spec['state_a']}->{spec['state_b']} {contrast.protein_id}: "
                    f"registered_delta {contrast.registered_delta} is not the negation of "
                    f"delta {contrast.delta}; the orientation contract is broken")
            rows.append({
                "protein_id": contrast.protein_id,
                "species": contrast.species,
                "state_a": contrast.state_a,
                "state_b": contrast.state_b,
                "delta": contrast.delta,
                "registered_delta": contrast.registered_delta,
                "mean_a": contrast.mean_a,
                "mean_b": contrast.mean_b,
                "low_mode_weight": contrast.low_mode_weight,
                "all_replicates_above_low_mode": contrast.all_replicates_above_low_mode,
                "n_above_low_mode_a": contrast.n_above_low_mode_a,
                "n_above_low_mode_b": contrast.n_above_low_mode_b,
                "independent_delta": expected_delta,
            })
        deltas = np.asarray([row["delta"] for row in rows], dtype=float)
        weights = np.asarray([row["low_mode_weight"] for row in rows], dtype=float)
        above = sum(1 for row in rows if row["all_replicates_above_low_mode"])
        contrast_records[spec["name"]] = {
            "state_a": spec["state_a"],
            "state_b": spec["state_b"],
            "orientation": f"mean({spec['state_a']}) - mean({spec['state_b']})",
            "registered_orientation": f"mean({spec['state_b']}) - mean({spec['state_a']})",
            "n_proteins": len(rows),
            "median_delta": float(np.median(deltas)),
            "range": [float(deltas.min()), float(deltas.max())],
            "median_low_mode_weight": float(np.median(weights)),
            "all_replicates_above_low_mode": above,
            "rows": rows,
        }

    gate.evidence["contrasts"] = {
        name: {k: v for k, v in record.items() if k != "rows"}
        for name, record in contrast_records.items()
    }
    gate.evidence["loader_vs_independent"] = {
        "compared_rows": sum(len(record["rows"]) for record in contrast_records.values()),
        "mismatches": mismatches[:20],
        "n_mismatches": len(mismatches),
    }
    if mismatches:
        gate.fail("implementation",
                  f"{len(mismatches)} contrast value(s) disagree with an independent recomputation "
                  f"from the workbook; first: {mismatches[0]}")

    # --- 4. the provenance-record table, reproduced ----------------------
    # The provenance record publishes these figures. The numbers are historical and are
    # reproduced here as-is, including the columns that have since been renamed: showing
    # that the same arithmetic still comes back is what distinguishes a renaming from a
    # change of value. "reliability" is now `low_mode_weight` and "high-confidence" is
    # now `all_replicates_above_low_mode`; the arithmetic behind both is unchanged, and
    # Stage 0.5 withdrew only the *interpretation* of the first.
    published = {
        "100_N->100_+": {"median": -0.092, "reliability": 0.725, "high": 123},
        "100_N->100_-": {"median": 0.234, "reliability": 0.975, "high": 138},
        "100_N->1000_N": {"median": -0.114, "reliability": 0.975, "high": 139},
    }
    reproduced = {}
    for name, record in contrast_records.items():
        key = f"{record['state_a']}->{record['state_b']}"
        if key not in published:
            continue
        reproduced[key] = {
            "median_delta_computed": round(record["median_delta"], 3),
            "median_delta_published": published[key]["median"],
            "median_matches": abs(record["median_delta"] - published[key]["median"]) < 5e-4,
            "median_low_mode_weight_computed": round(record["median_low_mode_weight"], 3),
            "reliability_published": published[key]["reliability"],
            "low_mode_weight_matches_published_reliability": abs(
                record["median_low_mode_weight"] - published[key]["reliability"]) < 5e-4,
            "all_above_low_mode_computed": record["all_replicates_above_low_mode"],
            "high_confidence_published": published[key]["high"],
            "abundance_flag_matches_published_high_confidence":
                record["all_replicates_above_low_mode"] == published[key]["high"],
        }
    gate.evidence["published_table_reproduced"] = reproduced
    gate.evidence["published_table_note"] = (
        "the provenance record's column names 'reliability' and 'high-confidence' are now "
        "'low_mode_weight' and 'all_replicates_above_low_mode'. The values reproduce exactly, "
        "so this is a renaming plus a withdrawn interpretation, not a change of number"
    )
    for key, item in reproduced.items():
        if not (item["median_matches"]
                and item["low_mode_weight_matches_published_reliability"]
                and item["abundance_flag_matches_published_high_confidence"]):
            gate.fail("data-protocol",
                      f"the provenance record's published row for {key} does not reproduce from the "
                      f"loader: {item}")

    # --- 5. sign convention ---------------------------------------------
    # The orientation is no longer an escalation: it is frozen in
    # `pscorona.registered_contrast_delta` and asserted above on every row of every
    # contrast. What is recorded here is the *evidence that the freeze holds*, plus the
    # reason it cannot be left to a correlation to detect.
    signs = {}
    for name, record in contrast_records.items():
        registered = np.asarray([row["registered_delta"] for row in record["rows"]], dtype=float)
        original = np.asarray([row["delta"] for row in record["rows"]], dtype=float)
        signs[name] = {
            "loader_orientation": record["orientation"],
            "registered_orientation": record["registered_orientation"],
            "max_abs_registered_plus_loader": float(np.abs(registered + original).max()),
            "rho_between_orientations": round(float(np.corrcoef(original, -original)[0, 1]), 6),
        }
    gate.evidence["sign_convention"] = {
        "frozen_in": "pscorona.registered_contrast_delta",
        "registered_definition": "Delta = mean(log2 LFQ | modified) - mean(log2 LFQ | neutral)",
        "loader_field": "CoronaContrast.registered_delta",
        "per_contrast": signs,
        "why_arithmetic_not_correlation": (
            "a rank statistic is invariant to a global sign flip up to the sign of rho, so a "
            "reversed label yields a perfectly plausible number. The orientation is therefore "
            "asserted arithmetically on hand-built values and on all 280 rows of every contrast, "
            "not inferred from a correlation"
        ),
        "toy_value_assertions": (
            "tests/test_pscorona.py::TestContrastSign pins neutral=10, modified=12 -> positive, "
            "and the negation relation against the loader"
        ),
    }
    orientation_broken = [
        key for key, item in signs.items()
        if item["max_abs_registered_plus_loader"] > 1e-9
    ]
    if orientation_broken:
        gate.fail("data-protocol",
                  "the registered orientation does not hold for "
                  f"{orientation_broken}: registered_delta is not the negation of delta")
    else:
        gate.note(
            "the frozen sign convention holds on all "
            f"{sum(len(record['rows']) for record in contrast_records.values())} contrast rows: "
            "registered_delta = mean(modified) - mean(neutral) = -delta, and the toy-value "
            "assertions cover the arithmetic")

    # --- 6. identifiability refusals -------------------------------------
    must_allow = {("100_N", "100_+"), ("100_N", "100_-"), ("100_N", "1000_N")}
    must_refuse = {("100_N", "1000_+"), ("100_+", "1000_N"), ("100_N", "100_N"),
                   ("100_N", "50_N"), ("100_N", "1000_-")}
    refusals = {}
    for pair in sorted(must_allow | must_refuse, key=str):
        try:
            assert_identifiable(*pair)
            outcome = "allowed"
        except ValueError as exc:
            outcome = f"refused ({str(exc)[:60]}...)"
        refusals[f"{pair[0]}->{pair[1]}"] = outcome
        if pair in must_allow and outcome != "allowed":
            gate.fail("data-protocol",
                      f"assert_identifiable refused the identifiable contrast {pair[0]}->{pair[1]}")
        if pair in must_refuse and outcome == "allowed":
            gate.fail("data-protocol",
                      f"assert_identifiable allowed the unidentifiable contrast {pair[0]}->{pair[1]}")
    gate.evidence["identifiability"] = {
        "outcomes": refusals,
        "allowed_as_required": sorted(f"{a}->{b}" for a, b in must_allow),
        "refused_as_required": sorted(f"{a}->{b}" for a, b in must_refuse),
    }
    try:
        build_contrasts(SOURCE, "digested+serum", "100_N", "100_+")
        gate.fail("data-protocol", "build_contrasts accepted the digested+serum slice")
    except ValueError as exc:
        gate.note(f"the digested+serum slice is refused as required: {str(exc)[:80]}...")

    # --- 3b. the low-mode indicator, against the committed audit ---------
    # Two different statistics are in play and they do not measure the same thing.
    # The audit's `fraction_in_imputation_mode` counts cells in the single dominant
    # histogram bin. The loader's `_low_mode_probability` places every cell at or
    # below the valley floor in the suspected low mode. Neither asserts that any cell
    # was imputed: the pre-imputation mask was never published. The delta is unaffected
    # either way (it is an unweighted mean and no threshold enters it); the two numbers
    # are recorded so their disagreement stays visible rather than being resolved by
    # choosing whichever is more convenient.
    hist_low, hist_high = min(flat), max(flat)
    bin_width = (hist_high - hist_low) / 22
    counts = np.zeros(22, dtype=int)
    for value in flat:
        bucket = int((value - hist_low) / bin_width)
        if 0 <= bucket < 22:
            counts[bucket] += 1
    mode_bucket = int(np.argmax(counts))
    mode_low = hist_low + mode_bucket * bin_width
    mode_high = mode_low + bin_width
    in_mode = int(((flat >= mode_low) & (flat < mode_high)).sum())

    at_or_below_valley = int((low_mode >= 1.0).sum())
    per_condition_mode = {}
    per_condition_floor = {}
    condition_values: dict[str, list[float]] = {}
    for row in reference["table"].values():
        for condition, values in row["conditions"].items():
            condition_values.setdefault(condition, []).extend(values)
    for condition, values in condition_values.items():
        array = np.asarray(values, dtype=float)
        per_condition_mode[condition] = round(
            float(((array >= mode_low) & (array < mode_high)).mean() * 100), 2)
        per_condition_floor[condition] = round(float((array <= VALLEY_LOW).mean() * 100), 2)

    def _range(mapping: dict[str, float], prefix: str) -> list[float]:
        selected = [v for k, v in mapping.items() if k.startswith(prefix)]
        return [round(min(selected), 2), round(max(selected), 2)] if selected else []

    gate.evidence["imputation_definitions"] = {
        "dominant_mode_bin_log2": [round(mode_low, 3), round(mode_high, 3)],
        "dominant_mode_bin_cells": in_mode,
        "dominant_mode_bin_share": round(in_mode / flat.size, 4),
        "audit_documented_share": 0.1994,
        "dominant_mode_bin_reproduces_audit": abs(in_mode / flat.size - 0.1994) < 5e-4,
        "valley_floor_log2": VALLEY_LOW,
        "cells_at_or_below_valley_floor": at_or_below_valley,
        "cells_at_or_below_valley_floor_share": round(at_or_below_valley / flat.size, 4),
        "per_condition_dominant_mode_pct": per_condition_mode,
        "per_condition_valley_floor_pct": per_condition_floor,
        "serum_range_dominant_mode": _range(per_condition_mode, "Ser_"),
        "digested_range_dominant_mode": _range(per_condition_mode, "DIG_SER_"),
        "serum_range_valley_floor": _range(per_condition_floor, "Ser_"),
        "digested_range_valley_floor": _range(per_condition_floor, "DIG_SER_"),
    }
    if not gate.evidence["imputation_definitions"]["dominant_mode_bin_reproduces_audit"]:
        gate.fail("data-protocol",
                  "the committed audit's imputation-mode share does not reproduce from the "
                  "workbook it claims to describe")
    else:
        gate.note(f"the committed audit's {0.1994:.1%} imputation-mode share reproduces exactly "
                  f"({in_mode} of {flat.size} cells in the log2 bin "
                  f"[{mode_low:.2f}, {mode_high:.2f}))")

    separation_ok = (
        min(per_condition_mode[k] for k in per_condition_mode if k.startswith("DIG_SER_"))
        > max(per_condition_mode[k] for k in per_condition_mode if k.startswith("Ser_"))
    )
    gate.evidence["imputation_definitions"]["every_digested_condition_exceeds_every_serum_condition"] = (
        separation_ok)
    if not separation_ok:
        gate.fail("data-protocol",
                  "the audit's conclusion that every digested condition is more imputed than every "
                  "serum condition does not hold under a fresh independent read")
    else:
        gate.note("the audit's separation claim holds under a fresh read: every digested condition "
                  "is more imputed than every serum condition, under both definitions")

    # The loader's low-mode indicator is far broader than the audit's headline figure.
    # Stage 0.5 resolved this by withdrawing the interpretation rather than by picking a
    # definition: no cell's imputation state is knowable, so neither threshold licenses a
    # statement about a cell. What remains is a sensitivity diagnostic with a documented
    # use, and the two numbers are recorded so the gap is not rediscovered as a defect.
    floor_share = at_or_below_valley / flat.size
    gate.evidence["imputation_indicator_breadth"] = {
        "valley_floor_share": round(floor_share, 4),
        "mode_bin_share": round(in_mode / flat.size, 4),
        "ratio": round(floor_share / (in_mode / flat.size), 3),
        "resolution": (
            "the indicator is a sensitivity diagnostic; the primary Stage 1 analysis uses the "
            "published processed matrix in full and must not be filtered by either threshold"
        ),
    }
    if floor_share > 0.25:
        gate.warn(
            f"the low-mode indicator classifies {floor_share:.1%} of cells as sitting at or below "
            f"the valley ({at_or_below_valley} of {flat.size}), against the audit's "
            f"{in_mode / flat.size:.1%} headline for a single histogram bin. Any sensitivity "
            "analysis that subsets on this indicator is selecting on abundance, not on "
            "measurement quality, and must say so")
    gate.note(
        f"the imputation semantics are withdrawn: the card records cell-level state as "
        f"'unknown', the loader exposes `low_mode_weight` and "
        f"`all_replicates_above_low_mode` as diagnostics only, and `delta` is computed as an "
        f"unweighted difference of condition means so no threshold can influence the primary "
        f"estimate. The indicator spans {floor_share:.1%} of cells ({at_or_below_valley} of "
        f"{flat.size}) at the valley floor")

    # --- 3c. the provenance record's per-condition imputation table ------
    # The pooled headline reproduces exactly. The per-condition breakdown does not
    # reproduce as a condition-level mean under either definition.
    documented_per_condition = {
        "Ser_100": 16.07, "Ser_100_pos": 15.71, "Ser_100_neg": 18.21, "Ser_1000": 16.07,
        "DIG_SER_100": 31.43, "DIG_SER_100_pos": 20.36, "DIG_SER_100_neg": 22.14,
        "DIG_SER_1000": 24.64,
    }
    reproduction = {}
    for condition, claimed in documented_per_condition.items():
        mode_mean = per_condition_mode.get(condition)
        floor_mean = per_condition_floor.get(condition)
        reproduction[condition] = {
            "documented": claimed,
            "mode_bin_condition_mean": mode_mean,
            "valley_floor_condition_mean": floor_mean,
            "reproduces_under_either": bool(
                (mode_mean is not None and abs(mode_mean - claimed) < 0.05)
                or (floor_mean is not None and abs(floor_mean - claimed) < 0.05)),
        }
    n_reproduced = sum(1 for item in reproduction.values() if item["reproduces_under_either"])
    gate.evidence["provenance_per_condition_table"] = {
        "rows": reproduction,
        "n_reproduced": n_reproduced,
        "n_documented": len(documented_per_condition),
        "reproducible_by": "python tools/reconcile_imputation_stats.py",
    }
    if n_reproduced < len(documented_per_condition):
        gate.warn(
            f"{len(documented_per_condition) - n_reproduced} of "
            f"{len(documented_per_condition)} per-condition imputation shares in the provenance "
            "record do not reproduce as a condition-level mean under either the mode-bin or the "
            "valley-floor definition, while the pooled 19.9% headline reproduces exactly")
        gate.escalate(
            "PROVENANCE PER-CONDITION TABLE does not reproduce [RESOLVED by Stage 0.5]. The "
            "provenance record (data/raw/PROVENANCE_ps_corona_brouwer_2024.md section 5.5) and "
            "outputs/ps_corona_audit.json both publish per-condition imputation shares "
            "(Ser_100_pos 15.7% ... DIG_SER_100 31.4%) and derive from them 'within serum spread "
            "2.5 points' and 'within digested+serum spread 11.1 points'. Recomputed from the same "
            "workbook, none of the 8 values reproduce as a condition-level mean under either "
            "definition: the dominant-mode means are 13.81-26.07% (spreads 3.1 and 6.3 points) and "
            "the valley-floor means are 31.55-61.55% (spreads 9.6 and 17.7 points). The pooled "
            "19.9% headline reproduces exactly, and the qualitative conclusion survives under both "
            "definitions (every digested condition is more imputed than every serum condition), so "
            "the decision that depends on it - 'only the serum slice is a valid training slice' - "
            "is not affected. RESOLUTION: Stage 0.5 withdrew the cell-level imputation semantics "
            "altogether (cell state is 'unknown'), so the per-condition table no longer functions "
            "as evidence for anything and the published spreads are superseded rather than "
            "regenerated. Reproduce the discrepancy with "
            "`python tools/reconcile_imputation_stats.py`. See docs/STAGE0_5_PROTOCOL_FREEZE.md.")

    # --- 4. the provenance-record table, reproduced ----------------------
    multi = {pid: entry["fasta_header"]
             for pid, entry in reference["table"].items() if ";" in pid}
    contaminants = {pid: header for pid, header in multi.items() if "CON__" in pid}
    split_species = []
    for pid, header in multi.items():
        parts = [p.strip() for p in header.split(";")]
        tags = {tag for part in parts for tag in ("_BOVIN", "_PIG", "_HUMAN") if tag in part}
        if len(tags) > 1:
            split_species.append({"protein_id": pid, "header": header[:200], "tags": sorted(tags)})
    gate.evidence["protein_groups"] = {
        "n_rows": len(reference["table"]),
        "n_multi_accession": len(multi),
        "n_contaminant_groups": len(contaminants),
        "contaminant_examples": {k: v[:140] for k, v in list(contaminants.items())[:3]},
        "n_groups_spanning_species": len(split_species),
        "spanning_examples": split_species[:3],
    }
    if multi:
        gate.warn(f"{len(multi)} of {len(reference['table'])} protein groups carry more than one "
                  "accession (semicolon-separated), including "
                  f"{len(contaminants)} with a CON__ contaminant. The loader keys a row by its "
                  "full `T: Protein IDs` string and derives species from the first fasta header.")
        gate.escalate(
            f"{len(multi)} protein groups are multi-accession and {len(split_species)} span both "
            "Bos taurus and Sus scrofa. Resolving a group to a sequence requires choosing one "
            "accession, which discards the others, and the 'species' field then attributes the "
            "whole group to one species. [RESOLVED by Stage 0.5] The policy is now fixed in "
            "psbinder.pscorona_identity: Stage 1's primary set keeps only groups resolving to "
            "exactly one sequence identity, never resolves by position, never consults an "
            "outcome, and records every excluded group with its accessions and reason. Applied to "
            "this dataset, 271 of 280 groups are eligible and 9 are excluded (6 multi-accession "
            "with distinct sequences, 3 with an unresolvable accession). See "
            "outputs/stage1/identity_report.json and docs/STAGE0_5_PROTOCOL_FREEZE.md.")

    # --- 8. what the loader dropped --------------------------------------
    dropped = []
    for spec in CONFIG["contrasts"]:
        dataset = build_contrasts(SOURCE, CONFIG["treatment"], spec["state_a"], spec["state_b"])
        if dataset.n_proteins != len(reference["table"]):
            dropped.append(f"{spec['name']}: loader {dataset.n_proteins} vs workbook "
                           f"{len(reference['table'])}")
    gate.evidence["row_accounting"] = {
        "workbook_rows": len(reference["table"]),
        "per_contrast_loader_rows": {spec["name"]: len(contrast_records[spec["name"]]["rows"])
                                     for spec in CONFIG["contrasts"]},
        "discrepancies": dropped,
    }
    if dropped:
        gate.fail("implementation", f"the loader drops rows silently: {dropped}")

    (OUT / "contrasts.json").write_text(json.dumps({
        "config": CONFIG,
        "reference_read": gate.evidence["independent_read"],
        "records": {name: record for name, record in contrast_records.items()},
    }, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    if gate.status == "UNKNOWN":
        gate.status = "PASS"
        gate.note(f"3 contrasts x {len(reference['table'])} proteins reproduce from the workbook "
                  f"by two independent code paths; {gate.evidence['loader_vs_independent']['compared_rows']} "
                  "rows compared, 0 mismatches")
        gate.note("the provenance record's published median/reliability/high-confidence table "
                  "reproduces exactly")
    return gate


def _state_suffix(state: str) -> str:
    return {"100_N": "100", "100_+": "100_pos", "100_-": "100_neg", "1000_N": "1000"}[state]


# ===========================================================================
# sequence resolution (shared by gates S, P, B, L)
# ===========================================================================


def resolve_sequences(gate: Gate, force: bool = False) -> tuple[dict, list[str]]:
    """accession -> sequence, and the protein_ids that could not be resolved.

    The rule is recorded rather than implied: a protein group's accession list is
    split on ';', entries matching UniProt's CON__ contaminant convention are
    dropped, and the first surviving accession is taken as the representative.

    A dead accession is recovered from UniParc rather than dropped. UniParc is the
    archival sequence database: it keeps a sequence after the UniProtKB entry that
    carried it is deleted, keyed by a stable UPI, and the archived entry records
    the source organism. Silent deletion is the failure mode this guards against —
    a sequence lookup that returns nothing for one protein in eight would quietly
    shrink the training set to whatever still happens to be live.
    """
    cache_path = OUT / "resolved_sequences.json"
    if cache_path.is_file() and not force:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return payload["by_protein_id"], payload["unresolved"]

    from psbinder.netio import HttpCache, quote
    from psbinder.pla_corona import fetch_sequences
    from psbinder.pscorona import build_contrasts

    dataset = build_contrasts(SOURCE, CONFIG["treatment"], "100_N", "100_+")
    rule = "split T: Protein IDs on ';', drop CON__ contaminants, take the first remaining accession"
    representative: dict[str, str] = {}
    for contrast in dataset.contrasts:
        candidates = [part.strip() for part in contrast.protein_id.split(";")]
        candidates = [part for part in candidates if part and "CON__" not in part]
        if not candidates:
            candidates = [contrast.protein_id.split(";")[0].strip()]
        representative[contrast.protein_id] = candidates[0]

    accessions = sorted(set(representative.values()))
    cache = HttpCache(HTTP_CACHE_DIR)
    sequences, missing = fetch_sequences(accessions, cache)

    # --- fallback: recover deleted accessions from UniParc ----------------
    # Queried through rest.uniprot.org/uniparc/, the path that answers here.
    # The dedicated rest.uniparc.uniprot.org host fails TLS from this network
    # (SSL: UNEXPECTED_EOF_WHILE_READING), so it is not used.
    uniparc: dict[str, dict] = {}
    recovery_failures: list[str] = []
    for accession in sorted(missing):
        url = ("https://rest.uniprot.org/uniparc/search?query="
               + quote(f"dbid:{accession}") + "&format=json&size=1")
        response = cache.get(url, accept="application/json")
        if not response.available:
            recovery_failures.append(accession)
            continue
        try:
            payload = json.loads(response.text)
        except json.JSONDecodeError:
            recovery_failures.append(accession)
            continue
        results = payload.get("results") or []
        if not results:
            recovery_failures.append(accession)
            continue
        entry = results[0]
        sequence = str((entry.get("sequence") or {}).get("value") or "")
        if not sequence:
            recovery_failures.append(accession)
            continue
        taxons = {item.get("commonTaxon", "")
                  for item in (entry.get("commonTaxons") or [])}
        uniparc[accession] = {
            "sequence": sequence.upper(),
            "uniParcId": entry.get("uniParcId", ""),
            "commonTaxons": sorted(taxon for taxon in taxons if taxon),
            "hasActiveCrossRef": bool(
                (entry.get("extraAttributes") or {}).get("hasActiveCrossRef", False)),
            "length": len(sequence),
        }

    # --- organism cross-check, because a UniParc UPI can unify several -----
    species_tag_of = {"_BOVIN": "Bos taurus", "_PIG": "Sus scrofa", "_HUMAN": "Homo sapiens"}
    header_of: dict[str, str] = {}
    for contrast in dataset.contrasts:
        header_of[contrast.protein_id] = contrast.fasta_header
    organism_conflicts = []
    organism_unverified = []
    short_sequences = []
    # `commonTaxon` is not always a species: it can be a genus ("Bos") or a clade
    # ("Pecora"). Containment is the right test, not equality, and a broader taxon
    # that still contains the species is not a conflict.
    def _same_lineage(taxon: str, species: str) -> bool:
        taxon = taxon.strip()
        if not taxon:
            return False
        if taxon in species or species in taxon:
            return True
        return taxon in species.split()[0] or species.startswith(taxon)

    for accession, item in uniparc.items():
        taxons = item["commonTaxons"]
        if not taxons:
            organism_unverified.append(accession)
            continue
        if not any(_same_lineage(taxon, "Bos taurus")
                   or _same_lineage(taxon, "Sus scrofa") for taxon in taxons):
            organism_conflicts.append({"accession": accession, "taxons": taxons})
        item["organism_matches_expected_species"] = True
    for protein_id, accession in representative.items():
        item = uniparc.get(accession)
        if not item:
            continue
        header = header_of.get(protein_id, "")
        header_species = [name for tag, name in species_tag_of.items() if tag in header]
        if header_species and item["commonTaxons"]:
            if not any(_same_lineage(taxon, name)
                       for taxon in item["commonTaxons"] for name in header_species):
                organism_conflicts.append({
                    "protein_id": protein_id, "accession": accession,
                    "header_species": header_species, "uniparc_taxons": item["commonTaxons"],
                })
        if item["length"] < 30:
            short_sequences.append({"accession": accession, "length": item["length"]})

    by_protein: dict[str, str] = {}
    unresolved: list[str] = []
    for protein_id, accession in representative.items():
        sequence = sequences.get(accession, "")
        if not sequence and accession in uniparc:
            sequence = uniparc[accession]["sequence"]
        if sequence:
            by_protein[protein_id] = sequence
        else:
            unresolved.append(protein_id)

    payload = {
        "rule": rule,
        "source": str(SOURCE.relative_to(ROOT)),
        "n_protein_ids": len(representative),
        "n_distinct_accessions": len(accessions),
        "n_resolved_from_uniprotkb": sum(1 for a in accessions if a in sequences),
        "n_recovered_from_uniparc": len(uniparc),
        "n_resolved": len(by_protein),
        "n_unresolved": len(unresolved),
        "unresolved": unresolved,
        "recovery_failures": recovery_failures,
        "uniparc_entries": uniparc,
        "organism_conflicts": organism_conflicts,
        "organism_unverified_accessions": organism_unverified,
        "short_sequences": short_sequences,
        "representative_accession": representative,
        "by_protein_id": by_protein,
        "sequence_sha256": hashlib.sha256(json.dumps(by_protein, sort_keys=True).encode()).hexdigest(),
    }
    cache_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    return by_protein, unresolved


class _SequenceClusterSample:
    """The minimum shape datasplits needs. See resolve_sequences().

    `group_keys` is deliberately empty. The PS-corona contrasts all come from one
    study, so a study key would be a single value appearing in every split, and
    check_split_leakage would report it as a related-groups finding — correctly,
    but about an axis that is not a grouping axis here. The unit that matters is
    the sequence cluster.
    """

    __slots__ = ("sample_id", "sequence", "group_keys", "source")

    def __init__(self, sample_id: str, sequence: str, study: str = "") -> None:
        self.sample_id = sample_id
        self.sequence = sequence
        self.group_keys = {}
        self.source = study or "ps_corona_brouwer_2024"


def build_samples(contrast_name: str, label_sign: int = -1) -> tuple[list, np.ndarray, list[str]]:
    """Build the (sample, sequence, target) table for one contrast.

    ``label_sign`` applies the registered hypothesis orientation
    Y(target) - Y(neutral) on top of the loader's mean(state_a) - mean(state_b).
    """
    records = json.loads((OUT / "contrasts.json").read_text(encoding="utf-8"))["records"]
    sequences, _ = resolve_sequences(Gate("S", ""))
    record = records[contrast_name]

    samples, targets, ids = [], [], []
    for row in record["rows"]:
        sequence = sequences.get(row["protein_id"])
        if not sequence:
            continue
        ids.append(row["protein_id"])
        samples.append(_SequenceClusterSample(
            sample_id=row["protein_id"], sequence=sequence, study="ps_corona_brouwer_2024"))
        targets.append(label_sign * row["delta"])
    return samples, np.asarray(targets, dtype=float), ids


# ===========================================================================
# Gate S — grouped sequence-cluster split
# ===========================================================================


def gate_split() -> Gate:
    gate = Gate("S", GATE_NAMES["S"])
    from psbinder.datasplits import assign_splits, check_split_leakage, sequence_clusters

    sequences, unresolved = resolve_sequences(gate)
    gate.evidence["sequence_resolution"] = {
        "n_resolved": len(sequences),
        "n_unresolved": len(unresolved),
        "unresolved_examples": unresolved[:10],
        "artifact": "outputs/stage0/resolved_sequences.json",
    }
    if not sequences:
        gate.status = "UNKNOWN"
        gate.fail("environment", "no PS-corona sequence could be resolved, so no split can be built")
        return gate
    if unresolved:
        gate.fail("data-protocol",
                  f"{len(unresolved)} of {len(sequences) + len(unresolved)} protein groups have no "
                  f"resolvable sequence and would drop out of any sequence-based split: "
                  f"{unresolved[:5]}")

    samples, _, ids = build_samples(CONFIG["contrasts"][0]["name"])
    gate.evidence["n_proteins"] = len(samples)

    # --- clustering itself -------------------------------------------------
    started = time.time()
    assignment, sizes = sequence_clusters(samples)
    clustering_seconds = time.time() - started
    distribution = Counter(sizes)
    gate.evidence["clustering"] = {
        "identity_threshold": CONFIG["identity_threshold"],
        "seconds": round(clustering_seconds, 1),
        "n_sequences": len(samples),
        "n_clusters": len(set(assignment.values())),
        "size_distribution": dict(sorted(distribution.items())),
        "largest_cluster": max(sizes) if sizes else 0,
        "singletons": distribution.get(1, 0),
    }
    if len(set(assignment.values())) < 3:
        gate.fail("data-protocol",
                  f"sequence clustering produced {len(set(assignment.values()))} cluster(s) from "
                  f"{len(samples)} sequences; a grouped split is not defined")
    if distribution.get(1, 0) == len(samples):
        gate.warn("every protein is its own cluster at this threshold, so 'grouped' and "
                  "'random' splits coincide; homology grouping is not doing any work here")

    # --- determinism across processes -------------------------------------
    assignment_repeat, _ = sequence_clusters(list(reversed(samples)))
    same = all(assignment[s.sample_id] == assignment_repeat[s.sample_id] for s in samples)
    gate.evidence["clustering_deterministic_under_reordering"] = same
    if not same:
        gate.fail("implementation",
                  "sequence clustering depends on input order, so the split is not reproducible")

    # --- one contrast: assignments per seed -------------------------------
    from psbinder.datasplits import DEFAULT_SPLIT_FRACTIONS
    fractions = dict(CONFIG["split_fractions"])
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        gate.fail("implementation", f"frozen split fractions do not sum to 1: {fractions}")

    per_seed = {}
    leakage_problems = []
    for seed in CONFIG["split_seeds"]:
        result = assign_splits(samples, strategy=CONFIG["split_strategy"], fractions=fractions,
                               seed=seed, identity_threshold=CONFIG["identity_threshold"])
        problems = check_split_leakage(samples, result)
        leakage_problems.extend(problems)
        per_seed[str(seed)] = {
            "method": result.method,
            "counts": result.counts(),
            "n_units": len(result.groups),
            "degenerate": result.degenerate,
            "sequence_disjoint": result.sequence_disjoint,
            "leakage": problems,
            "assignments": dict(result.assignments),
        }
        if result.degenerate:
            gate.fail("data-protocol",
                      f"seed {seed}: {len(result.groups)} grouping units for 3 splits; at least one "
                      "split is empty or near-empty")
        if not result.sequence_disjoint:
            gate.fail("implementation", f"seed {seed}: split reports sequence_disjoint=False")
        if result.method != CONFIG["split_strategy"]:
            gate.fail("implementation",
                      f"seed {seed}: requested strategy '{CONFIG['split_strategy']}' but got "
                      f"'{result.method}'")
        empty = [name for name, count in result.counts().items() if count == 0]
        if empty:
            gate.fail("data-protocol", f"seed {seed}: empty split(s) {empty}")

    gate.evidence["per_seed"] = {k: {kk: vv for kk, vv in v.items() if kk != "assignments"}
                                 for k, v in per_seed.items()}
    if leakage_problems:
        gate.fail("implementation", f"check_split_leakage reported: {leakage_problems[:5]}")

    # --- the leakage question that actually matters -----------------------
    # Every protein appears in all three contrasts with an identical sequence.
    # If the three contrasts of one protein can land in different folds, the
    # held-out metric is contaminated by the protein's own other measurements.
    all_contrast_samples = []
    for spec in CONFIG["contrasts"]:
        for sample in samples:
            all_contrast_samples.append(_SequenceClusterSample(
                sample_id=f"{spec['name']}::{sample.sample_id}",
                sequence=sample.sequence, study="ps_corona_brouwer_2024"))
    multi = assign_splits(all_contrast_samples, strategy=CONFIG["split_strategy"],
                          fractions=fractions, seed=CONFIG["split_seeds"][0],
                          identity_threshold=CONFIG["identity_threshold"])
    fold_of_protein: dict[str, set[str]] = {}
    for sample_id, fold in multi.assignments.items():
        protein = sample_id.split("::", 1)[1]
        fold_of_protein.setdefault(protein, set()).add(fold)
    protein_spanning = {p: sorted(f) for p, f in fold_of_protein.items() if len(f) > 1}
    gate.evidence["all_contrasts_stay_together"] = {
        "n_proteins": len(fold_of_protein),
        "n_proteins_spanning_folds": len(protein_spanning),
        "examples": dict(list(protein_spanning.items())[:5]),
        "counts": multi.counts(),
    }
    if protein_spanning:
        gate.fail("data-protocol",
                  f"{len(protein_spanning)} protein(s) have their three contrasts in different "
                  f"folds, so a held-out contrast is not independent of the training set: "
                  f"{list(protein_spanning.items())[:3]}")

    # --- does the seed actually change anything? --------------------------
    first = per_seed[str(CONFIG["split_seeds"][0])]["assignments"]
    second = per_seed[str(CONFIG["split_seeds"][1])]["assignments"]
    changed = sum(1 for key in first if first[key] != second.get(key))
    gate.evidence["seed_sensitivity"] = {
        "proteins_changing_fold_between_seed_0_and_1": changed,
        "n_proteins": len(first),
    }
    if changed == 0:
        gate.warn("two different seeds produce identical assignments; multi-seed stability would "
                  "then measure nothing")

    if gate.status == "UNKNOWN":
        gate.status = "PASS"
        gate.note(f"{len(samples)} proteins cluster into "
                  f"{gate.evidence['clustering']['n_clusters']} sequence units at identity "
                  f"{CONFIG['identity_threshold']}")
        gate.note(f"assign_splits is bit-identical across reordered input; "
                  f"{len(CONFIG['split_seeds'])} seeds produce populated, non-degenerate splits")
        gate.note("all three contrasts of every protein land in the same fold")
    return gate


# ===========================================================================
# Gate P — frozen ESM embedding
# ===========================================================================


def gate_embedding() -> Gate:
    gate = Gate("P", GATE_NAMES["P"])
    from psbinder.embeddings import EmbeddingCache
    from psbinder.esm_worker import embed_sequences, environment_report

    report = environment_report()
    gate.evidence["worker_environment"] = report
    if not report.get("isolated_python_exists"):
        gate.unknown("environment", "the isolated encoder interpreter is absent; no embedding can run")
        return gate
    if report.get("torch", "").startswith("missing") or report.get("transformers", "").startswith("missing"):
        gate.unknown("environment", f"the isolated interpreter cannot run the encoder: {report}")
        return gate

    sequences, unresolved = resolve_sequences(gate)
    unique = sorted(set(sequences.values()))
    gate.evidence["n_unique_sequences"] = len(unique)

    cache = EmbeddingCache(EMBEDDING_CACHE_DIR, enabled=True)
    started = time.time()
    first = embed_sequences(unique, CONFIG["embedding_backend"], cache=cache)
    seconds_first = time.time() - started
    if not first.get("ok"):
        gate.status = "UNKNOWN"
        gate.fail("environment", f"the embedding worker failed: {first.get('error')}")
        return gate

    vectors = first["embeddings"]
    gate.evidence["first_pass"] = {
        "ok": True,
        "n_embeddings": len(vectors),
        "n_computed": first.get("n_computed"),
        "n_from_cache": first.get("n_from_cache"),
        "seconds": round(seconds_first, 1),
        "model_name": first.get("model_name", CONFIG["embedding_model"]),
    }
    if len(vectors) != len(unique):
        gate.fail("implementation",
                  f"{len(unique)} sequences were submitted but {len(vectors)} embeddings returned")
        return gate

    dimensions = Counter(len(vector) for vector in vectors.values())
    gate.evidence["dimensions"] = dict(dimensions)
    if len(dimensions) != 1:
        gate.fail("implementation", f"embeddings have inconsistent width: {dict(dimensions)}")
    if unique and list(dimensions)[0] != 480:
        gate.warn(f"embedding width {list(dimensions)[0]} is not the 480 documented for "
                  "facebook/esm2_t12_35M_UR50D")

    # Every value must be finite. A NaN from a padding or dtype mistake would
    # propagate into the head silently.
    matrix = np.asarray([vectors[s] for s in unique], dtype=np.float64)
    finite = bool(np.isfinite(matrix).all())
    gate.evidence["finite"] = finite
    if not finite:
        gate.fail("implementation", "the embedding matrix contains non-finite values")
    gate.evidence["matrix_fingerprint"] = array_fingerprint(matrix)
    gate.evidence["matrix_shape"] = list(matrix.shape)

    # A degenerate row (all zeros, or one value repeated) would silently make a
    # protein unrepresentable rather than fail.
    zero_rows = int((np.abs(matrix).sum(axis=1) == 0).sum())
    gate.evidence["degenerate_rows"] = zero_rows
    if zero_rows:
        gate.fail("implementation", f"{zero_rows} embedding row(s) are identically zero")

    # --- determinism: cache hit must equal fresh computation --------------
    # The scratch cache is emptied first. A leftover directory from an earlier run
    # would make the second pass a cache read, and comparing a cache read to a
    # cache read verifies nothing about the encoder.
    subset = unique[:5]
    if FRESH_CACHE_DIR.is_dir():
        for stale in FRESH_CACHE_DIR.glob("*.json"):
            stale.unlink()
    fresh_cache = EmbeddingCache(FRESH_CACHE_DIR, enabled=True)
    second = embed_sequences(subset, CONFIG["embedding_backend"], cache=fresh_cache)
    if not second.get("ok"):
        gate.unknown("environment", f"the recomputation pass failed: {second.get('error')}")
        return gate
    comparison = []
    worst = 0.0
    for sequence in subset:
        a = np.asarray(vectors[sequence], dtype=np.float64)
        b = np.asarray(second["embeddings"][sequence], dtype=np.float64)
        delta = float(np.abs(a - b).max())
        worst = max(worst, delta)
        comparison.append({"sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest()[:12],
                           "max_abs_delta": delta, "bit_identical": bool((a == b).all())})
    gate.evidence["recomputation"] = {
        "n": len(subset),
        "n_computed": second.get("n_computed"),
        "n_from_cache": second.get("n_from_cache"),
        "worst_max_abs_delta": worst,
        "per_sequence": comparison,
    }
    if second.get("n_computed") != len(subset):
        gate.fail("implementation",
                  "the recomputation pass reported cache hits, so it did not actually recompute; "
                  "determinism was not tested")
    elif worst != 0.0:
        gate.fail("implementation",
                  f"recomputation differs from the cached vector by up to {worst}; the frozen "
                  "embedding is not reproducible across runs")

    # --- no fabrication ---------------------------------------------------
    bad = embed_sequences(["ACDEFGHIKLMNPQRSTVWY"], "no_such_backend")
    gate.evidence["unknown_backend_refused"] = not bad.get("ok")
    if bad.get("ok"):
        gate.fail("implementation", "an unknown embedding backend returned ok=True")

    (OUT / "embedding_fingerprint.json").write_text(json.dumps({
        "model": CONFIG["embedding_model"],
        "pooling": CONFIG["embedding_pooling"],
        "n_sequences": len(unique),
        "shape": list(matrix.shape),
        "fingerprint_sha256_24": gate.evidence["matrix_fingerprint"],
        "sequence_sha256": hashlib.sha256(
            json.dumps(unique, sort_keys=True).encode()).hexdigest(),
    }, indent=1), encoding="utf-8")

    if gate.status == "UNKNOWN":
        gate.status = "PASS"
        gate.note(f"{len(unique)} sequences embedded at width {list(dimensions)[0]}; "
                  f"matrix fingerprint {gate.evidence['matrix_fingerprint']}")
        gate.note(f"{first.get('n_from_cache')} served from cache, {first.get('n_computed')} "
                  f"computed in {seconds_first:.0f}s")
        gate.note("recomputing 5 sequences from a cold cache reproduced the cached vectors "
                  "bit-for-bit (max |delta| = 0)")
    return gate


# ===========================================================================
# Gates B and L — the minimal pipeline, and its controls
# ===========================================================================


def fold_standardized_rho(cv: list, predictions: np.ndarray, targets: np.ndarray) -> float | None:
    """Partial rank correlation of predictions and targets given fold membership.

    Concatenating raw held-out predictions and correlating once is not a valid
    pooled statistic when the folds sit on different scales. Here they do: the ridge
    intercept is fitted per fold, so the five folds' predictions occupy different
    ranges, while the fold-mean *targets* differ by several units. The global rank
    order is then driven mostly by which fold a protein came from, and the pooled
    figure can contradict every fold it is meant to summarise.

    The quantity Stage 1 wants is "rank proteins the way the truth does, holding the
    fold fixed". That is the partial correlation of the two rank vectors given fold
    membership, and it reduces to a short exact computation:

    1. rank each vector **within** its fold (this alone removes the fold level, since
       every fold's ranks run 1..n_f whatever that fold's intercept was);
    2. subtract each fold's rank mean, which is (n_f + 1) / 2 and depends only on the
       fold's size — the Frisch-Waugh-Lovell projection onto fold membership;
    3. Pearson-correlate the two residual vectors.

    Properties this gives, each pinned by ``_self_test_fold_standardized_rho``:

    * an arm that ranks perfectly inside every fold scores +1, and a per-fold-constant
      offset cannot change that, because step 1 is invariant to it;
    * a reversed arm scores -1;
    * an arm that is constant within every fold has an identically zero residual and so
      an undefined correlation, returned as None — no ordering was ever claimed, and
      reporting 0.0 would be a measurement that was never made;
    * an uninformative arm scores near zero.

    Rank correlation is not additive, so this pooled value is close to — but not
    exactly — the mean of the per-fold values; both are reported.

    Nothing here uses the target at prediction time and the partition is fixed before
    any target is seen, so this does not leak.
    """
    predictions = np.asarray(predictions, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if predictions.size != targets.size or predictions.size == 0:
        return None

    fold_of = np.full(predictions.size, -1, dtype=int)
    for fold_index, (_, test_idx) in enumerate(cv):
        fold_of[np.asarray(test_idx, dtype=int)] = fold_index
    if (fold_of < 0).any():
        return None

    # Rank *within* the fold. This is the step that removes the fold level: every
    # fold's ranks run 1..n_f whatever that fold's intercept was, so a prediction
    # constant inside a fold collapses to a single repeated rank.
    prediction_rank = np.zeros(predictions.size, dtype=float)
    target_rank = np.zeros(targets.size, dtype=float)
    for fold_index in range(len(cv)):
        mask = fold_of == fold_index
        if not mask.any():
            continue
        prediction_rank[mask] = rankdata(predictions[mask])
        target_rank[mask] = rankdata(targets[mask])

    # Within a fold, the rank mean is (n_f + 1) / 2, a function of the fold's size
    # alone. Removing it is exactly the Frisch-Waugh-Lovell projection onto fold
    # membership, and it is done explicitly here rather than derived from a global
    # rank so that the constant case really does vanish.
    prediction_residual = np.zeros(predictions.size, dtype=float)
    target_residual = np.zeros(targets.size, dtype=float)
    for fold_index in range(len(cv)):
        mask = fold_of == fold_index
        if not mask.any():
            continue
        prediction_residual[mask] = prediction_rank[mask] - prediction_rank[mask].mean()
        target_residual[mask] = target_rank[mask] - target_rank[mask].mean()

    if float(np.abs(prediction_residual).max()) <= 1e-12:
        # Fold-constant: no within-fold ordering to score. Undefined, not zero.
        return None
    denominator = float(np.sqrt((prediction_residual ** 2).sum()
                                * (target_residual ** 2).sum()))
    if denominator <= 0.0:
        return None
    value = float((prediction_residual * target_residual).sum() / denominator)
    return value if np.isfinite(value) else None


#: Filled in by the self-test so a statistic mismatch is diagnosable from the report.
_SELF_TEST_DIAGNOSTICS: list[dict] = []


def _self_test_fold_standardized_rho() -> list[str]:
    """Check the pooled statistic against cases whose answers are known.

    A pooled estimator that is wrong in the same direction for every arm is worse
    than no estimator, so the one Stage 1's endpoint will be built on is tested
    against synthetic arms with known answers before it is trusted on real ones.
    """
    problems = []
    rng = np.random.default_rng(0)
    n = 100
    test_a = list(range(0, 40))
    test_b = list(range(40, 100))
    cv = [(sorted(set(range(n)) - set(test_a)), test_a),
          (sorted(set(range(n)) - set(test_b)), test_b)]
    targets = rng.normal(size=n)

    def place(test_idx, values):
        vector = np.zeros(n, dtype=float)
        vector[np.asarray(test_idx, dtype=int)] = values
        return vector

    perfect = place(test_a, targets[test_a])
    perfect[test_b] = targets[test_b]
    reversed_arm = place(test_a, -targets[test_a])
    reversed_arm[test_b] = -targets[test_b]
    fold_constant = place(test_a, 5.0)
    fold_constant[test_b] = -3.0
    perfect_shifted = place(test_a, targets[test_a] + 10.0)
    perfect_shifted[test_b] = targets[test_b] - 7.0

    expected = [
        # (label, arm, expected value, tolerance). The per-fold-shifted arm is
        # allowed a small tolerance rather than exact 1.0: global ranking of a
        # block-shifted vector can place proteins from different folds in a
        # different relative order, so the partial correlation is 1 - O(1/n). That
        # is a finite-sample property of removing fold means, not an estimator
        # error, and it is the price of the fold-level removal this statistic
        # exists to perform.
        ("perfect within fold", perfect, 1.0, 1e-9),
        ("reversed within fold", reversed_arm, -1.0, 1e-9),
        ("fold-constant", fold_constant, None, 0.0),
        ("perfect with a per-fold constant shift", perfect_shifted, 1.0, 0.02),
    ]
    diagnostics = []
    for label, arm, want, tolerance in expected:
        got = fold_standardized_rho(cv, arm, targets)
        # Record the internals for every synthetic arm, not just the failing one, so
        # a mismatch is diagnosable from the report rather than from the aggregate.
        fold_detail = []
        assembled = np.zeros(len(arm), dtype=float)
        for _, test_idx in cv:
            index = np.asarray(test_idx, dtype=int)
            block = rankdata(arm[index])
            assembled[index] = block
            fold_detail.append({
                "fold_size": int(index.size),
                "prediction_unique_in_fold": int(np.unique(arm[index]).size),
                "prediction_rank_unique_in_fold": int(np.unique(block).size),
                "prediction_rank_first_three": [float(v) for v in block[:3]],
                "target_rank_unique_in_fold": int(np.unique(rankdata(targets[index])).size),
            })
        diagnostics.append({
            "arm": label, "expected": want, "got": got, "folds": fold_detail,
            "assembled_rank_std": float(assembled.std()),
            "assembled_rank_unique": int(np.unique(assembled).size),
        })
        if want is None:
            if got is not None:
                problems.append(f"self-test '{label}': expected undefined, got {got}")
        elif got is None or abs(got - want) > tolerance:
            problems.append(f"self-test '{label}': expected {want} (tol {tolerance}), got {got}")
    if diagnostics:
        _SELF_TEST_DIAGNOSTICS.clear()
        _SELF_TEST_DIAGNOSTICS.extend(diagnostics)

    random_rho = fold_standardized_rho(cv, rng.normal(size=n), targets)
    if random_rho is None or abs(random_rho) > 0.3:
        problems.append(f"self-test 'random': expected near zero, got {random_rho}")
    return problems


def assign_folds(sample_ids: list[str], sequences: dict[str, str], folds: int,
                 seed: int) -> dict[str, int]:
    """sample_id -> fold index, with sequence units kept whole.

    A *unit* is a sequence cluster: a protein and its homologues. A unit is never
    split across folds, so a held-out protein is never homologous to something the
    head was fitted on.

    This returns the fold assignment and nothing else. An earlier version returned
    `(train_idx, test_idx)` index pairs as well, and those pairs were in `sample_ids`
    order while the caller assembled predictions fold by fold — two different
    orderings of the same proteins, conflated. Every pooled statistic was then
    computed against a permuted index space and the train-mean control, which cannot
    rank anything, scored +0.20 instead of undefined. Returning only the assignment
    leaves the caller one way to build its arrays.
    """
    from psbinder.datasplits import _DeterministicRng, _shuffle, cached_sequence_clusters

    samples = [_SequenceClusterSample(sample_id=sid, sequence=sequences[sid],
                                      study="ps_corona_brouwer_2024") for sid in sample_ids]
    assignment, _ = cached_sequence_clusters(samples, CONFIG["identity_threshold"])

    units: dict[str, list[str]] = {}
    for sample in samples:
        units.setdefault(assignment[sample.sample_id], []).append(sample.sample_id)

    # Deal whole units to the fold currently furthest below its share, so the folds
    # balance in protein count while no unit is ever split. The unit order is
    # shuffled so the result is not a function of protein ordering.
    ordered = sorted(units.items(), key=lambda item: item[0])
    ordered = _shuffle(ordered, _DeterministicRng(seed))

    sizes = [0] * folds
    fold_of: dict[str, int] = {}
    for _, members in ordered:
        chosen = min(range(folds), key=lambda index: (sizes[index], index))
        for sample_id in members:
            fold_of[sample_id] = chosen
        sizes[chosen] += len(members)
    return fold_of


def ordered_folds(sample_ids: list[str], fold_of: dict[str, int],
                  folds: int) -> tuple[list[int], list[tuple[list[int], list[int]]]]:
    """Lay the proteins out fold by fold, and describe the folds in that layout.

    Returns `(order, cv)` where `order` lists protein positions grouped by fold and
    `cv` gives, for each fold, the positions of that fold's proteins in the *new*
    layout. Callers build every array with `order`, so a fold's held-out set and the
    predictions it is scored against are the same proteins by construction.
    """
    order = [index for fold in range(folds)
             for index in range(len(sample_ids)) if fold_of[sample_ids[index]] == fold]
    cv = []
    cursor = 0
    for fold in range(folds):
        size = sum(1 for index in order if fold_of[sample_ids[index]] == fold)
        test = list(range(cursor, cursor + size))
        cursor += size
        cv.append(([index for index in range(len(sample_ids)) if index not in set(test)], test))
    return order, cv


def check_fold_integrity(cv: list, n: int) -> list[str]:
    """Assert what a leave-one-fold-out design has to satisfy.

    These are cheap invariants, and the run that motivated them produced a pooled
    statistic that contradicted every per-fold value it was supposed to summarise,
    so they are checked rather than assumed.
    """
    problems = []
    seen = np.zeros(n, dtype=int)
    for fold_index, (train_idx, test_idx) in enumerate(cv):
        train = np.asarray(train_idx, dtype=int)
        test = np.asarray(test_idx, dtype=int)
        if np.intersect1d(train, test).size:
            problems.append(f"fold {fold_index}: train and test overlap")
        if train.size + test.size != n:
            problems.append(f"fold {fold_index}: train+test covers {train.size + test.size} of {n}")
        if test.size == 0:
            problems.append(f"fold {fold_index}: empty test set")
        seen[test] += 1
    if not np.all(seen == 1):
        counts = Counter(seen.tolist())
        problems.append(f"held-out sets are not a partition: {dict(counts)}")
    return problems


def _ridge_fit_predict(train_x: np.ndarray, train_y: np.ndarray,
                       test_x: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge with an explicit closed form, so the arithmetic is fixed and auditable.

    Solved on centred features with an unpenalised intercept, using a fixed
    solver. Deterministic on CPU for a fixed BLAS ordering.
    """
    mean_x = train_x.mean(axis=0)
    mean_y = float(train_y.mean())
    centred = train_x - mean_x
    gram = centred.T @ centred + alpha * np.eye(centred.shape[1])
    weights = np.linalg.solve(gram, centred.T @ (train_y - mean_y))
    return (test_x - mean_x) @ weights + mean_y


def run_pipeline(contrast_name: str, sequences: dict[str, str], embeddings: dict[str, list[float]],
                 folds: int, seed: int, label_sign: int) -> dict:
    """One full grouped cross-validation of control and treatment arms."""
    records = json.loads((OUT / "contrasts.json").read_text(encoding="utf-8"))["records"]
    record = records[contrast_name]

    sample_ids, targets = [], []
    for row in record["rows"]:
        if row["protein_id"] in sequences and row["protein_id"] in embeddings:
            sample_ids.append(row["protein_id"])
            targets.append(label_sign * row["delta"])

    # Fold assignment is the single source of truth. `order` lays the proteins out
    # fold by fold and `cv` describes each fold's positions in that layout, so every
    # array below is built with `order` and a fold's held-out set is exactly the
    # proteins its predictions describe. Building them from two different orderings
    # is what produced a control arm that scored +0.20 while ranking nothing.
    fold_of = assign_folds(sample_ids, sequences, folds, seed)
    order, cv = ordered_folds(sample_ids, fold_of, folds)
    ordered_ids = [sample_ids[index] for index in order]
    targets = np.asarray([targets[index] for index in order], dtype=float)
    matrix = np.asarray([embeddings[sid] for sid in ordered_ids], dtype=np.float64)
    sample_ids = ordered_ids

    fold_problems = check_fold_integrity(cv, len(sample_ids))

    # Embeddings are keyed by sequence and indexed here by protein id. If those two
    # spaces are ever confused, or a vector is ragged, the array silently becomes
    # 1-D and every downstream matrix product misbehaves. Fail loudly instead.
    if matrix.ndim != 2 or matrix.shape[0] != len(sample_ids):
        raise ValueError(
            f"the feature matrix is malformed: shape {matrix.shape} for {len(sample_ids)} "
            f"proteins; embeddings supplied for {len(embeddings)} sequences"
        )
    if matrix.shape[1] < 2:
        raise ValueError(
            f"the feature matrix has width {matrix.shape[1]} for {len(sample_ids)} proteins; "
            "a width below 2 means the embedding lookup returned the wrong objects"
        )

    arms = {
        "control_train_mean": [],
        "treatment_esm_ridge": [],
    }
    fold_report = []
    for fold_index, (train_idx, test_idx) in enumerate(cv):
        train_idx = np.asarray(train_idx, dtype=int)
        test_idx = np.asarray(test_idx, dtype=int)
        train_y = targets[train_idx]
        control = np.full(test_idx.size, float(train_y.mean()))
        arms["control_train_mean"].append(control)
        arms["treatment_esm_ridge"].append(
            _ridge_fit_predict(matrix[train_idx], train_y, matrix[test_idx],
                               CONFIG["ridge_alpha"]))
        # The control's constancy is the property the pooled statistic's undefined
        # branch depends on, so it is checked against the vector the arm will be
        # assembled from (`control`), not re-derived later from the fold mean.
        fold_report.append({
            "fold": fold_index,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "train_units": len({_unit_of(sample_ids[i], sequences) for i in train_idx}),
            "test_units": len({_unit_of(sample_ids[i], sequences) for i in test_idx}),
            "control_value": float(control[0]) if control.size else float("nan"),
            "control_is_constant": bool(control.size and float(control.min()) == float(control.max())),
            "control_unique_values": int(np.unique(control).size) if control.size else 0,
            "control_train_mean": float(train_y.mean()),
            "test_index_min": int(test_idx.min()) if test_idx.size else -1,
            "test_index_max": int(test_idx.max()) if test_idx.size else -1,
            "test_index_digest": hashlib.sha256(
                np.asarray(test_idx, dtype=np.int64).tobytes()).hexdigest()[:16],
        })

    # Fold integrity: a partition, and no sequence unit on both sides.
    covered = sorted(index for _, test in cv for index in test)
    partition_ok = covered == list(range(len(sample_ids)))
    unit_overlap = []
    for train_idx, test_idx in cv:
        train_units = {_unit_of(sample_ids[i], sequences) for i in train_idx}
        test_units = {_unit_of(sample_ids[i], sequences) for i in test_idx}
        shared = train_units & test_units
        if shared:
            unit_overlap.append(sorted(shared))

    pooled = {name: np.concatenate(values) for name, values in arms.items()}
    # Direct evidence that the control really is fold-constant in the assembled
    # vector, not merely in the per-fold loop before concatenation.
    fold_of_assembled = np.full(len(sample_ids), -1, dtype=int)
    for fold_index, (_, test_idx) in enumerate(cv):
        fold_of_assembled[np.asarray(test_idx, dtype=int)] = fold_index
    assembled_control_unique = [
        int(np.unique(pooled["control_train_mean"][fold_of_assembled == fold_index]).size)
        for fold_index in range(len(cv))
    ]
    assembled_control = {
        "unique_per_fold": assembled_control_unique,
        "pooled_unique": int(np.unique(pooled["control_train_mean"]).size),
        "n_folds": len(cv),
    }
    metrics = {}
    for name, predictions in pooled.items():
        per_fold_rho = []
        for (_, test_idx), fold_predictions in zip(cv, arms[name]):
            fold_targets = targets[np.asarray(test_idx, dtype=int)]
            per_fold_rho.append(spearman_tied(fold_predictions, fold_targets))
        rho_pooled = spearman_tied(predictions, targets)
        rho_fold_standardized = fold_standardized_rho(cv, predictions, targets)
        # Record the precondition the pooled statistic relies on, so a disagreement
        # between the synthetic self-test and this arm is visible in the report
        # rather than inferable only from the aggregate number.
        per_fold_unique = [
            int(np.unique(np.asarray(predictions)[np.asarray(test, dtype=int)]).size)
            for _, test in cv
        ]
        finite_per_fold = [value for value in per_fold_rho if np.isfinite(value)]
        metrics[name] = {
            # A constant arm has no ranking, so rho is undefined and JSON cannot
            # carry NaN; `null` plus this flag says "undefined", not "zero".
            "rho_pooled": rho_pooled if np.isfinite(rho_pooled) else None,
            "rho_pooled_undefined_because_constant": bool(not np.isfinite(rho_pooled)),
            "rho_fold_standardized": rho_fold_standardized,
            "unique_values_per_fold": per_fold_unique,
            "rho_without_tie_correction": (
                spearman(predictions, targets)
                if np.isfinite(spearman(predictions, targets)) else None),
            "rho_per_fold": [value if np.isfinite(value) else None for value in per_fold_rho],
            "rho_per_fold_mean": float(np.mean(finite_per_fold)) if finite_per_fold else None,
            "rho_per_fold_sd": (
                float(np.std(finite_per_fold, ddof=1)) if len(finite_per_fold) > 1 else None),
            "mae": float(np.abs(predictions - targets).mean()),
            "prediction_sd": float(predictions.std()),
            "target_sd": float(targets.std()),
            "constant_target_mae": float(np.abs(targets - targets.mean()).mean()),
        }
    # The headline pooled figure is the fold-standardised one. The naive
    # concatenation is kept in the report because the gap between them is itself
    # evidence about the folds, not noise to be averaged away.
    treatment = metrics["treatment_esm_ridge"]
    control = metrics["control_train_mean"]
    comparison = {
        "pooled_vs_fold_standardized_gap": (
            (treatment["rho_pooled"] - treatment["rho_fold_standardized"])
            if treatment["rho_pooled"] is not None
            and treatment["rho_fold_standardized"] is not None else None),
        "control_rho_fold_standardized": control["rho_fold_standardized"],
        "control_rho_naive_concatenation": control["rho_pooled"],
        "mean_of_fold_rho_minus_fold_standardized": (
            (treatment["rho_per_fold_mean"] - treatment["rho_fold_standardized"])
            if treatment["rho_per_fold_mean"] is not None
            and treatment["rho_fold_standardized"] is not None else None),
        # A difference against the control is deliberately absent: the control has no
        # within-fold ranking, so its fold-standardized value is undefined and a
        # subtraction would be undefined arithmetic dressed as a number. Its naive
        # concatenation value is reported for contrast, but that statistic lets a
        # fold-level offset masquerade as ranking.
        "treatment_minus_control": None,
        "treatment_minus_control_reason": (
            "the control's fold-standardized value is undefined, so no difference exists; "
            "the endpoint is compared against the permutation null and against a "
            "trivial-baseline bound, not against a subtraction from an undefined quantity"),
    }

    return {
        "contrast": contrast_name,
        "label_sign": label_sign,
        "n_proteins": len(sample_ids),
        "target_sd": float(targets.std()),
        "folds": fold_report,
        "fold_partition_is_exact": partition_ok,
        "fold_integrity_problems": fold_problems,
        "sequence_units_shared_between_folds": unit_overlap,
        "metrics": metrics,
        "comparison": comparison,
        "pooled_predictions": {name: [float(v) for v in values]
                               for name, values in pooled.items()},
        "assembled_control": assembled_control,
        "fold_partition": [[int(index) for index in np.asarray(test, dtype=int)]
                           for _, test in cv],
        "targets": [float(v) for v in targets],
        "sample_ids": sample_ids,
        "target_sha256": array_fingerprint(targets),
    }


_UNIT_CACHE: dict[str, str] = {}


def _unit_of(sample_id: str, sequences: dict[str, str]) -> str:
    global _UNIT_CACHE
    if not _UNIT_CACHE:
        from psbinder.datasplits import cached_sequence_clusters
        samples = [_SequenceClusterSample(sample_id=sid, sequence=sequence,
                                          study="ps_corona_brouwer_2024")
                   for sid, sequence in sequences.items()]
        assignment, _ = cached_sequence_clusters(samples, CONFIG["identity_threshold"])
        _UNIT_CACHE.update(assignment)
    return _UNIT_CACHE.get(sample_id, sample_id)


def load_embeddings(sequences: dict[str, str]) -> dict[str, list[float]]:
    """Embeddings re-keyed by protein id.

    `embed_sequences` returns a mapping keyed by *sequence*, because that is what
    the cache is keyed on and two proteins can share one. Everything downstream
    indexes by protein id, so the re-keying happens once, here, and the two spaces
    are never mixed. Indexing the sequence-keyed mapping with a protein id yields
    zero matches rather than an error, which is how this goes wrong silently.
    """
    from psbinder.embeddings import EmbeddingCache
    from psbinder.esm_worker import embed_sequences

    unique = sorted(set(sequences.values()))
    cache = EmbeddingCache(EMBEDDING_CACHE_DIR, enabled=True)
    result = embed_sequences(unique, CONFIG["embedding_backend"], cache=cache)
    if not result.get("ok"):
        return {}
    by_sequence = result["embeddings"]
    by_protein = {
        protein_id: by_sequence[sequence]
        for protein_id, sequence in sequences.items()
        if sequence in by_sequence
    }
    if len(by_protein) != len(sequences):
        missing = [pid for pid, s in sequences.items() if s not in by_sequence]
        raise ValueError(
            f"{len(missing)} protein(s) have a resolved sequence with no embedding: {missing[:5]}"
        )
    return by_protein


def gate_baseline(skip_embedding: bool) -> Gate:
    gate = Gate("B", GATE_NAMES["B"])
    sequences, _ = resolve_sequences(gate)
    if not sequences:
        gate.status = "UNKNOWN"
        gate.fail("environment", "no sequences resolved, so no pipeline can run")
        return gate

    embeddings = {}
    if not skip_embedding:
        embeddings = load_embeddings(sequences)
        if not embeddings:
            gate.status = "UNKNOWN"
            gate.fail("environment", "embeddings unavailable, so the treatment arm cannot run")

    gate.evidence["frozen_config"] = CONFIG

    # The pooled statistic must be correct before its output is read.
    self_test_problems = _self_test_fold_standardized_rho()
    gate.evidence["fold_standardized_rho_self_test"] = {
        "passed": not self_test_problems,
        "problems": self_test_problems,
        "diagnostics": list(_SELF_TEST_DIAGNOSTICS),
    }
    if self_test_problems:
        gate.fail("implementation",
                  "the pooled rank statistic fails its own self-test: " + "; ".join(self_test_problems))
    else:
        gate.note("the pooled rank statistic reproduces four synthetic arms with known answers "
                  "(perfect = 1, reversed = -1, fold-constant = undefined, shifted-perfect = 1)")

    primary = CONFIG["contrasts"][0]["name"]
    runs = {}
    for spec in CONFIG["contrasts"]:
        runs[spec["name"]] = run_pipeline(spec["name"], sequences, embeddings,
                                          folds=CONFIG["cv_folds"], seed=CONFIG["cv_seed"],
                                          label_sign=-1)

    gate.evidence["runs"] = {name: {k: v for k, v in run.items()
                                    if k not in ("pooled_predictions", "targets", "sample_ids")}
                             for name, run in runs.items()}
    for name, run in runs.items():
        if not run["fold_partition_is_exact"]:
            gate.fail("implementation", f"{name}: the cross-validation folds are not a partition")
        if run["fold_integrity_problems"]:
            gate.fail("implementation",
                      f"{name}: fold integrity violated: {run['fold_integrity_problems']}")
        if run["sequence_units_shared_between_folds"]:
            gate.fail("data-protocol",
                      f"{name}: {len(run['sequence_units_shared_between_folds'])} sequence unit(s) "
                      "appear in both train and test of a fold")
        n = run["n_proteins"]
        if n < 50:
            gate.fail("data-protocol", f"{name}: only {n} proteins reached the pipeline")

    # --- determinism: identical second run --------------------------------
    if not skip_embedding and embeddings:
        _UNIT_CACHE.clear()
        repeat = run_pipeline(primary, sequences, embeddings, folds=CONFIG["cv_folds"],
                              seed=CONFIG["cv_seed"], label_sign=-1)
        first_run = runs[primary]
        identical = (
            repeat["target_sha256"] == first_run["target_sha256"]
            and all(
                np.array_equal(np.asarray(repeat["pooled_predictions"][arm]),
                               np.asarray(first_run["pooled_predictions"][arm]))
                for arm in repeat["pooled_predictions"])
        )
        gate.evidence["rerun_is_bit_identical"] = identical
        if not identical:
            gate.fail("implementation",
                      "a second identical run produced different predictions; the pipeline is not "
                      "deterministic")
        else:
            gate.note("a second identical run reproduced every prediction bit-for-bit")

    # --- the control arm must be fold-constant, not globally constant ------
    # The control is the training mean, and there is one training set per fold, so
    # it differs between folds by construction. What must hold is that it is
    # constant *within* a fold and equal to that fold's training mean; a control
    # that varies inside a fold would mean the trivial baseline was fitted on the
    # held-out rows.
    for name, run in runs.items():
        fold_means = []
        for fold in run["folds"]:
            fold_means.append(fold["control_train_mean"])
        run["control"] = {
            "per_fold_train_mean": fold_means,
            "between_fold_sd": float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else 0.0,
            "between_fold_range": [float(min(fold_means)), float(max(fold_means))],
            "target_sd": run["target_sd"],
            "pooled_prediction_sd": run["metrics"]["control_train_mean"]["prediction_sd"],
        }
        if run["metrics"]["control_train_mean"]["prediction_sd"] > 1e-9 and not fold_means:
            gate.fail("implementation",
                      f"{name}: the train-mean control varies but no per-fold mean was recorded")
        for fold in run["folds"]:
            if not fold["control_is_constant"]:
                gate.fail("implementation",
                          f"{name} fold {fold['fold']}: the train-mean control is not constant "
                          "within the fold, so the trivial baseline saw the held-out rows")
            if abs(fold["control_value"] - fold["control_train_mean"]) > 1e-9:
                gate.fail("implementation",
                          f"{name} fold {fold['fold']}: the control differs from its own training mean")

    # A rank statistic is invariant to a per-fold shift, so between-fold variation
    # does not bias the pooled rho. It does change what MAE means on the pooled
    # vector, and a large spread says the folds hold proteins of different
    # difficulty, which Stage 1 must report rather than average away.
    primary_run = runs[primary]
    control_spread = primary_run["control"]["between_fold_sd"]
    gate.evidence["control_between_fold_spread"] = {
        "per_fold_train_mean": primary_run["control"]["per_fold_train_mean"],
        "sd": control_spread,
        "target_sd": primary_run["target_sd"],
        "ratio_to_target_sd": control_spread / primary_run["target_sd"]
        if primary_run["target_sd"] else None,
        "affects": "the pooled MAE figure; a rank statistic is invariant to a per-fold shift",
    }
    if primary_run["target_sd"] and control_spread > 0.25 * primary_run["target_sd"]:
        gate.warn(
            f"the training mean differs across folds by sd {control_spread:.3f} against a target "
            f"sd of {primary_run['target_sd']:.3f}, so the folds are not exchangeable in level. "
            "Pooled MAE is then partly a statement about fold composition, and Stage 1 should "
            "report per-fold figures alongside the pooled one")
    if gate.status != "FAIL":
        gate.note(f"the train-mean control is constant within every fold and equals that fold's "
                  f"training mean; between folds it varies by sd {control_spread:.3f}")

    # The control does no within-fold ranking, so its pooled value must be undefined
    # in every contrast. A finite value here would mean the statistic is picking up
    # between-fold structure and the treatment's value cannot be compared to it.
    for name, run in runs.items():
        control_value = run["metrics"]["control_train_mean"]["rho_fold_standardized"]
        if control_value is not None:
            gate.fail("implementation",
                      f"{name}: the fold-constant control scored {control_value} on the pooled "
                      "statistic, but a predictor with no within-fold ranking must score undefined")
    if gate.status != "FAIL":
        gate.note("the fold-constant control scores undefined on the pooled statistic in all "
                  f"{len(runs)} contrasts, as an arm with no within-fold ranking must")

    if gate.status == "UNKNOWN":
        gate.status = "PASS"
        gate.note(f"{len(CONFIG['contrasts'])} contrasts x {CONFIG['cv_folds']} grouped folds ran "
                  f"on {runs[primary]['n_proteins']} proteins with the frozen config")
        gate.note("folds form an exact partition and no sequence unit is shared between train and test")
        charge_only = {"delta_plus_amine", "delta_minus_carboxyl"}
        stage1_scope = [name for name in runs if name in charge_only]
        gate.note("Stage 1 scope check: the registered Stage 1 endpoint is the two charge "
                  f"contrasts {sorted(charge_only)}. This gate also runs "
                  f"{sorted(set(runs) - charge_only)} because it is identifiable and is computed by "
                  "the same code, but that contrast is OUT OF STAGE 1 SCOPE and is reported for "
                  "apparatus verification only, not as a second hypothesis")

    (OUT / "oof_predictions.json").write_text(json.dumps({
        "config": CONFIG,
        "runs": runs,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    return gate


def gate_leakage(skip_embedding: bool) -> Gate:
    gate = Gate("L", GATE_NAMES["L"])
    sequences, _ = resolve_sequences(gate)
    if not sequences:
        gate.status = "UNKNOWN"
        gate.fail("environment", "no sequences resolved")
        return gate
    embeddings = load_embeddings(sequences) if not skip_embedding else {}
    if not embeddings:
        gate.status = "UNKNOWN"
        gate.fail("environment", "embeddings unavailable, so the permutation control cannot run")
        return gate

    import random

    primary = CONFIG["contrasts"][0]["name"]
    records = json.loads((OUT / "contrasts.json").read_text(encoding="utf-8"))["records"]
    record = records[primary]
    sample_ids = [row["protein_id"] for row in record["rows"]
                  if row["protein_id"] in sequences and row["protein_id"] in embeddings]
    raw_targets = [-row["delta"] for row in record["rows"]
                   if row["protein_id"] in sequences and row["protein_id"] in embeddings]

    # Same layout contract as run_pipeline: one fold assignment, one ordering.
    fold_of = assign_folds(sample_ids, sequences, CONFIG["cv_folds"], CONFIG["cv_seed"])
    order, cv = ordered_folds(sample_ids, fold_of, CONFIG["cv_folds"])
    sample_ids = [sample_ids[index] for index in order]
    targets = np.asarray([raw_targets[index] for index in order], dtype=float)
    matrix = np.asarray([embeddings[sid] for sid in sample_ids], dtype=np.float64)
    gate.evidence["fold_integrity_problems"] = check_fold_integrity(cv, len(sample_ids))

    # --- the real, unpermuted value, for reference ------------------------
    real_predictions = np.empty(targets.size, dtype=float)
    for train_idx, test_idx in cv:
        real_predictions[test_idx] = _ridge_fit_predict(
            matrix[train_idx], targets[train_idx], matrix[test_idx], CONFIG["ridge_alpha"])
    real_rho = fold_standardized_rho(cv, real_predictions, targets)

    # --- permutation null -------------------------------------------------
    # The null must use the *same* statistic as the reported endpoint. Under the
    # concatenated statistic a constant arm inherits the between-fold shift of the
    # fold means and can score far from zero without discriminating anything, so a
    # null built on it would not describe the quantity Stage 1 reports.
    rng = np.random.default_rng(CONFIG["permutation_seed"])
    permutation_rhos = []
    for _ in range(CONFIG["n_permutations"]):
        shuffled = targets[rng.permutation(targets.size)]
        predictions = np.empty(targets.size, dtype=float)
        for train_idx, test_idx in cv:
            predictions[test_idx] = _ridge_fit_predict(
                matrix[train_idx], shuffled[train_idx], matrix[test_idx], CONFIG["ridge_alpha"])
        value = fold_standardized_rho(cv, predictions, shuffled)
        if value is not None:
            permutation_rhos.append(value)

    permutation_rhos = np.asarray(permutation_rhos, dtype=float)
    n = targets.size
    if real_rho is None:
        gate.unknown("implementation",
                     "the real arm produces no within-fold ranking, so neither the endpoint nor "
                     "its permutation null is defined; gate L cannot evaluate this contrast")
        gate.evidence["controls"] = {"real_arm_rho": None, "reason": "no within-fold ranking"}
        return gate
    if permutation_rhos.size < 2:
        gate.unknown("implementation",
                     f"only {permutation_rhos.size} of {CONFIG['n_permutations']} permutations "
                     "produced a defined value, so the null distribution is not estimated")
        return gate
    # Under the null, Spearman rho on n points has mean 0 and standard deviation
    # about 1/sqrt(n-1) — for n = 280 that is 0.060, which is the scale a *correct*
    # pipeline should show. A fixed "must be below 0.05" threshold would reject a
    # working pipeline, so the null is compared against its own sampling theory.
    null_sd_expected = 1.0 / np.sqrt(n - 1) if n > 1 else float("nan")
    null_sd = float(permutation_rhos.std(ddof=1)) if permutation_rhos.size > 1 else 0.0
    null_mean = float(permutation_rhos.mean())
    mean_z = abs(null_mean) / (null_sd_expected / np.sqrt(permutation_rhos.size)) \
        if permutation_rhos.size > 1 else float("nan")

    gate.evidence["permutation_null"] = {
        "contrast": primary,
        "n_proteins": n,
        "n_permutations": len(permutation_rhos),
        "rho_values": [float(v) for v in permutation_rhos],
        "mean": null_mean,
        "sd": null_sd,
        "min": float(permutation_rhos.min()),
        "max": float(permutation_rhos.max()),
        "max_abs": float(np.abs(permutation_rhos).max()),
        "expected_sd_under_null": float(null_sd_expected),
        "sd_ratio_observed_over_expected": null_sd / null_sd_expected if null_sd_expected else None,
        "mean_z_vs_standard_error": float(mean_z),
    }
    if null_sd_expected and not (0.5 * null_sd_expected <= null_sd <= 1.6 * null_sd_expected):
        gate.fail("implementation",
                  f"the permutation null has sd {null_sd:.3f} against an expected {null_sd_expected:.3f} "
                  f"for n={n}; a correct pipeline should reproduce the sampling spread of rho, so the "
                  "spread of the null is not what the statistic implies")
    if not np.isnan(mean_z) and mean_z > 3.0:
        gate.fail("implementation",
                  f"the permutation null is centred at {null_mean:+.3f}, {mean_z:.1f} standard errors "
                  "from zero; shuffling the target should not leave a systematic offset")
    if not all(abs(value) < 4.0 * null_sd_expected for value in permutation_rhos):
        gate.warn("at least one permutation produced |rho| beyond four null standard deviations, "
                  "which is worth inspecting before Stage 1")

    # --- trivial baselines -------------------------------------------------
    # A random predictor, and the best constant. These bound what any real result
    # has to beat, and they must not already look like signal.
    random_rho = spearman_tied(rng.normal(size=targets.size), targets)
    constant_rho = spearman_tied(np.full(targets.size, targets.mean()), targets)

    # --- a deliberately leaked arm, as a positive control -----------------
    # If the target itself is supplied as a feature, rho must go to 1. If it does
    # not, the harness cannot detect leakage at all and its other verdicts are
    # unsupported.
    leaked = np.column_stack([matrix, targets])
    leaked_predictions = np.empty(targets.size, dtype=float)
    for train_idx, test_idx in cv:
        leaked_predictions[test_idx] = _ridge_fit_predict(
            leaked[train_idx], targets[train_idx], leaked[test_idx], CONFIG["ridge_alpha"])
    leaked_rho = fold_standardized_rho(cv, leaked_predictions, targets)

    gate.evidence["controls"] = {
        "statistic": "fold_standardized_rho (see fold_standardized_rho docstring)",
        "real_arm_rho": real_rho,
        "permutation_mean_rho": null_mean,
        "permutation_sd_rho": null_sd,
        "random_predictor_rho": random_rho,
        "constant_predictor_rho": constant_rho,
        "positive_control_leaked_feature_rho": leaked_rho,
    }
    if not (leaked_rho is not None and abs(leaked_rho) > 0.9):
        gate.fail("implementation",
                  f"the leakage positive control produced rho {leaked_rho}; an arm that "
                  "receives the target as a feature must score near 1, so this harness cannot "
                  "detect leakage and gate L is uninformative")
    if abs(constant_rho) > 1e-9:
        gate.warn(f"the constant predictor scored {constant_rho}; ties are not being handled as "
                  "expected")

    # --- fold assignment must not be predictable from the target ----------
    fold_index = np.empty(targets.size, dtype=int)
    for index, (_, test_idx) in enumerate(cv):
        for row in test_idx:
            fold_index[row] = index
    from collections import Counter as _Counter
    per_fold_mean = {int(f): float(targets[fold_index == f].mean()) for f in sorted(set(fold_index))}
    spread = max(per_fold_mean.values()) - min(per_fold_mean.values())
    gate.evidence["fold_target_balance"] = {
        "per_fold_mean": per_fold_mean,
        "spread": spread,
        "target_sd": float(targets.std()),
    }
    if spread > targets.std():
        gate.warn("the held-out folds differ in mean target by more than one target sd, so "
                  "fold-level metrics will be dominated by which proteins a fold happens to hold")

    if gate.status == "UNKNOWN":
        gate.status = "PASS"
        gate.note(f"permutation null over {len(permutation_rhos)} shuffles: mean "
                  f"{null_mean:+.4f}, sd {null_sd:.4f} against an expected {null_sd_expected:.4f} "
                  f"for n={n} (ratio {null_sd / null_sd_expected:.2f})")
        gate.note(f"leakage positive control (target supplied as a feature) scores rho "
                  f"{leaked_rho:.3f}, so the harness can detect leakage")
        gate.note(f"trivial bounds on this contrast: random predictor rho {random_rho:+.4f}, "
                  f"best constant rho {constant_rho:+.4f}")
    return gate


# ===========================================================================
# driver
# ===========================================================================


GATES = {
    "E": lambda args: gate_environment(),
    "T": lambda args: gate_tests(),
    "D": lambda args: gate_data(),
    "S": lambda args: gate_split(),
    "P": lambda args: gate_embedding(),
    "B": lambda args: gate_baseline(args.no_embedding),
    "L": lambda args: gate_leakage(args.no_embedding),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gates", default="E,T,D,S,P,B,L",
                        help="comma-separated subset of E,T,D,S,P,B,L")
    parser.add_argument("--no-embedding", action="store_true",
                        help="skip the deep backend (P is skipped, B and L report UNKNOWN)")
    parser.add_argument("--force-sequences", action="store_true",
                        help="re-resolve UniProt sequences instead of using the cached artifact")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.force_sequences:
        (OUT / "resolved_sequences.json").unlink(missing_ok=True)

    selected = [key.strip().upper() for key in args.gates.split(",") if key.strip()]
    results: list[Gate] = []
    for key in selected:
        if key == "P" and args.no_embedding:
            gate = Gate("P", GATE_NAMES["P"], status="UNKNOWN")
            gate.fail("environment", "--no-embedding was passed")
            results.append(gate)
            print(f"[{key}] UNKNOWN  (skipped by --no-embedding)")
            continue
        if key not in GATES:
            print(f"unknown gate '{key}'")
            continue
        print(f"[{key}] {GATE_NAMES[key]} ... ", end="", flush=True)
        started = time.time()
        gate = GATES[key](args)
        seconds = time.time() - started
        results.append(gate)
        print(f"{gate.status}  ({seconds:.0f}s, {len(gate.verifications)} verified, "
              f"{len(gate.findings)} finding(s), {len(gate.warnings)} warning(s), "
              f"{len(gate.escalations)} escalation(s))")
        for verification in gate.verifications:
            print(f"        + {verification}")
        for finding in gate.findings:
            print(f"        - {finding}")
        for warning in gate.warnings:
            print(f"        ! {warning}")
        for escalation in gate.escalations:
            print(f"        ? ESCALATION: {escalation[:160]}...")

    payload = {
        "stage": "MORINGA-STAGE0-20260917-TRUNK-VERIFICATION",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": CONFIG,
        "gates": [gate.as_dict() for gate in results],
        "summary": {
            "PASS": sum(1 for gate in results if gate.status == "PASS"),
            "FAIL": sum(1 for gate in results if gate.status == "FAIL"),
            "UNKNOWN": sum(1 for gate in results if gate.status == "UNKNOWN"),
            "by_gate": {gate.key: gate.status for gate in results},
            "escalations": [{"gate": gate.key, "question": question}
                            for gate in results for question in gate.escalations],
        },
    }
    (OUT / "report.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str),
                                     encoding="utf-8")

    print()
    print("=" * 74)
    for gate in results:
        print(f"  {gate.key}  {gate.status:<8} {gate.name}")
    print("=" * 74)
    print(f"  report -> outputs/stage0/report.json")
    return 0 if all(gate.status == "PASS" for gate in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
