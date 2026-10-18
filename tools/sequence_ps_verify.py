"""Read-only independent checkpoint replay and frozen-input audit; no fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(directory):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from psbinder.product.sequence_model import SequenceHead
    data = json.loads((directory / "inputs.json").read_text(encoding="utf-8"))
    result = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    challenge = json.loads((directory / "challenge.json").read_text(encoding="utf-8"))
    started = json.loads((directory / "fit_started.json").read_text(encoding="utf-8"))
    encoded = json.loads((directory / "encoding_manifest.json").read_text(encoding="utf-8"))
    for path, expected in data["source_sha256"].items():
        assert digest(ROOT / path) == expected, path
    assert digest(directory / "encoding_runner_snapshot.py") == encoded["encoder_script_sha256"]
    assert digest(directory / "fit_runner_snapshot.py") == started["runner_sha256"]
    assert digest(directory / "task_head_snapshot.py") == started["head_sha256"]
    assert digest(ROOT / "src/psbinder/product/sequence_model.py") == started["head_sha256"]
    assert digest(directory / "features.npz") == encoded["features_sha256"]
    weights = ROOT / "cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots" / encoded["model_revision"] / "model.safetensors"
    assert digest(weights) == encoded["weights_sha256"]
    assert digest(directory / "inputs.json") == encoded["inputs_sha256"] == started["inputs_sha256"]
    assert digest(directory / "results.json") == challenge["results_sha256"]
    assert digest(directory / "fit_started.json") == result["fit_started_sha256"]
    assert digest(directory / "encoding_manifest.json") == started["encoding_manifest_sha256"]
    arrays = np.load(directory / "features.npz")
    train = [i for i, row in enumerate(data["records"]) if row["split"] == "train"]
    test = [i for i, row in enumerate(data["records"]) if row["split"] == "test"]
    assert not any(row["sequence"] == data["challenge"]["sequence"] for row in data["records"])
    assert all(row["challenge_s_short"] < data["protocol"]["challenge_exclusion_s_short"] for row in data["records"])
    torch.set_num_threads(1)
    predictions, case_scores = [], []
    for seed in data["protocol"]["seeds"]:
        name = f"ESM_MLP_seed{seed}"
        assert digest(directory / (name + ".safetensors")) == result["model_sha256"][name + ".safetensors"]
        assert digest(directory / (name + "_scaler.npz")) == result["scaler_sha256"][name + "_scaler.npz"]
        scaler = np.load(directory / (name + "_scaler.npz"))
        assert np.array_equal(scaler["mean"], arrays["X"][train].mean(0))
        assert np.array_equal(scaler["std"], np.maximum(arrays["X"][train].std(0), 1e-6))
        model = SequenceHead(480, data["protocol"]["hidden_dim"], data["protocol"]["dropout"])
        model.load_state_dict(load_file(directory / (name + ".safetensors")))
        model.task_trained = True
        standardized = (arrays["X"][test] - scaler["mean"]) / scaler["std"]
        predictions.append(model.predict(torch.tensor(standardized, dtype=torch.float32)).numpy())
        case_scores.append(float(model.predict(torch.tensor((arrays["challenge"] - scaler["mean"]) / scaler["std"], dtype=torch.float32))[0]))
    expected = [r["ESM_MLP"] for r in result["test_predictions"]]
    assert np.allclose(np.mean(predictions, axis=0), expected, atol=1e-7, rtol=0)
    assert abs(float(np.mean(case_scores)) - challenge["ensemble_proxy_score"]) < 1e-7
    assert not result["particle_adsorption_validated"] and not result["common_microplastics_validated"]
    return {"verification": "PASS", "checks": ["raw_inputs_and_protocol", "archived_source_snapshots", "encoder_weights_and_features",
            "train_only_standardization", "heldout_candidate_exclusion", "checkpoint_and_scaler_hashes", "test_prediction_replay", "candidate_score_replay"],
            "retraining_performed": False, "empirical_model_gate_passed": result["proxy_signal_gate_passed"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs/sequence_ps_v1/run01")
    args = parser.parse_args()
    print(json.dumps(verify(args.run_dir), ensure_ascii=True))
