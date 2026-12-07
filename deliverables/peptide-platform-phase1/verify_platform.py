"""Replay the ACE training artifacts and exercise the local HTTP request contract."""
from io import BytesIO
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch

from analyze import load_scorer, registry
from serve_analyzer import handler_for, request_analysis
from train_f09 import ENDPOINT, load
from train_f19 import classifier, encode, metrics
from train_f24 import digest

ROOT = Path(__file__).resolve().parent


def replay(encoder, folder, trainer, endpoint, rows, label_column):
    report = json.loads((folder / "report.json").read_text())
    assert digest(ROOT / trainer) == report["trainer_sha256"]
    assert all(digest(folder/k) == v for k,v in report["files"].items())
    splits = json.loads((folder / "splits.json").read_text())
    x, _ = encode(encoder, rows)
    with np.load(folder / "scaler.npz", allow_pickle=False) as scaler:
        x = (x[splits["test"]] - torch.from_numpy(scaler["mean"])) / torch.from_numpy(scaler["std"])
    predictions = []
    for entry in report["endpoints"][endpoint]["models"]:
        assert digest(folder / entry["file"]) == entry["sha256"]
        head = classifier(480).eval()
        head.load_state_dict(load_file(folder / entry["file"]))
        with torch.inference_mode():
            predictions.append(head(x).sigmoid().numpy())
    scores = np.mean(predictions, axis=0)
    with (folder / "predictions.csv").open(newline="") as stream:
        recorded = list(csv.DictReader(stream))
    labels = np.array([rows[i]["label"] for i in splits["test"]])
    assert [int(r["dataset_row"]) for r in recorded] == splits["test"]
    assert np.array_equal(labels, [int(r[label_column]) for r in recorded])
    np.testing.assert_allclose(scores, [float(r["score"]) for r in recorded], rtol=0, atol=2e-6)
    assert metrics(labels, scores) == report["endpoints"][endpoint]["all_test"]
    print(f"PASS {report['module']}: 3 checkpoint replays, {len(labels)} held-out predictions")


def response(method, path, payload=None, content_type="application/json", origin=None):
    body = b"" if payload is None else json.dumps(payload).encode()
    headers = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1:8766", "Connection: close"]
    if origin:
        headers.append("Origin: " + origin)
    if method == "POST":
        headers.extend([f"Content-Type: {content_type}", f"Content-Length: {len(body)}"])
    request = BytesIO(("\r\n".join(headers)+"\r\n\r\n").encode()+body)
    output = bytearray()
    socket = SimpleNamespace(makefile=lambda *args: request, sendall=output.extend)
    with patch.object(handler_for(None).__bases__[0], "log_message"):
        handler_for(None)(socket, ("127.0.0.1", 1234), SimpleNamespace(server_port=8766))
    head, data = bytes(output).split(b"\r\n\r\n", 1)
    return int(head.split()[1]), data


def test_routes(encoder):
    code, page = response("GET", "/")
    assert code == 200 and b"Peptide Function Analyzer" in page
    code, data = response("GET", "/api/modules")
    assert code == 200 and len(json.loads(data)["modules"]) == 29
    available = {"F01", "F02", "F03", "F04", "F09", "F10", "F12", "F15", "F19", "F21", "F23", "F24", "S01"}
    assert set(json.loads(data)["available_modules"]) == available
    code, data = response("POST", "/api/analyze", {"sequence":"AHK","modules":["F09","F19"]})
    assert code == 200 and {m["status"] for m in json.loads(data)["modules"]} == {"encoder_required"}
    assert response("POST", "/api/analyze", {"sequence":"A*","modules":["F09"]})[0] == 400
    assert response("POST", "/api/analyze", {"sequence":"AHK"}, "text/plain")[0] == 415
    assert response("POST", "/api/analyze", {"sequence":"AHK"}, origin="https://example.com")[0] == 403
    assert response("GET", "/other")[0] == 404
    scorer = load_scorer(encoder)
    seq = "AEKLLYYKAWKL"
    with patch.object(scorer.encoder, "forward", wraps=scorer.encoder.forward) as call:
        result = request_analysis({"sequence":seq, "material":"PS"}, encoder)
        assert call.call_count == 1 and result["module_count"] == 29
    active = {r["module_id"]:r for r in result["modules"] if r["predictions"]}
    assert set(active) == available
    assert sum(len(row["predictions"]) for row in active.values()) == 14
    assert abs(active["F24"]["predictions"][0]["value"] - float(scorer.score([seq]).mean())) < 1e-6
    print("PASS HTTP handlers: HTML, catalog, status-only results, error paths")
    code, data = response("POST", "/api/analyze", {"sequence":"MTWNVWPR","modules":["F24"],"material":"PS"})
    assert code == 200 and json.loads(data)["modules"][0]["status"] == "outside_training_domain"
    print("PASS inference: 29 catalog modules, 13 scored, 14 endpoints, one shared encoder forward")


def test_new_routes_against_saved_scores(encoder):
    _, classifiers = registry()
    for module in ("F01", "F02", "F03", "F04", "F12", "F21", "F23", "S01"):
        folder = (ROOT / classifiers[module]["report"]).parent
        bundle = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
        with (folder / "predictions.csv").open(newline="") as stream:
            recorded = list(csv.DictReader(stream))
        replayed = 0
        for row in recorded:
            sequence = bundle["peptides"][int(row["dataset_row"])]["sequence"]
            result = request_analysis({"sequence": sequence, "modules": [module]}, encoder)["modules"][0]
            if not result["predictions"]:
                continue
            np.testing.assert_allclose(result["predictions"][0]["value"], float(row["score"]), rtol=0, atol=3e-6)
            assert result["evidence"]["status"] == "benchmark_match"
            replayed += 1
            if replayed == 3:
                break
        assert replayed == 3
        print(f"PASS {module}: {replayed} analyzer scores match saved test predictions")


if __name__ == "__main__":
    from train_f10 import ENDPOINT as DPPIV, prepare as prepare_f10
    from train_f15 import ENDPOINT as AIP, prepare as prepare_f15
    encoder, data = map(Path, sys.argv[1:])
    workbook = data / "ace_source.xlsx"
    ace = ROOT / "runs" / "f09_plm4ace_cpu"
    assert digest(workbook) == json.loads((ace / "report.json").read_text())["dataset_sha256"]
    rows, _ = load(workbook)
    replay(encoder, ace, "train_f09.py", ENDPOINT, rows, "high_activity_label")
    dppiv = ROOT / "runs" / "f10_unidl4biopep_cpu"
    dppiv_input = SimpleNamespace(train=data/"DPPIV_train.xlsx", test=data/"DPPIV_test.xlsx")
    rows, _, _ = prepare_f10(dppiv_input)
    replay(encoder, dppiv, "train_f10.py", DPPIV, rows, "inhibitor_label")
    rows, _, _, _ = prepare_f15(data)
    replay(encoder, ROOT / "runs" / "f15_aipmdl_cpu", "train_f15.py", AIP, rows, "benchmark_label")
    test_routes(encoder)
    test_new_routes_against_saved_scores(encoder)
