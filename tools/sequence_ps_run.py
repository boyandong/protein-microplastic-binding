"""Actual frozen ESM encoding, small-head fitting, then one held-out case inspection.

Run with the isolated PyTorch interpreter. This experiment never changes customer
rules or historical experiments. Scores concern a weak-control peptide proxy task.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from sequence_ps_prepare import freeze, sha


def load_inputs(directory: Path) -> dict:
    data = json.loads((directory / "inputs.json").read_text(encoding="utf-8"))
    if sha(ROOT / "config/sequence_ps_v1.json") != data["protocol_sha256"]:
        raise ValueError("Protocol changed after freeze")
    for path, expected in data["source_sha256"].items():
        if sha(ROOT / path) != expected:
            raise ValueError("Input changed after freeze: " + path)
    return data


def encode(directory: Path, data: dict) -> None:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    config = data["protocol"]
    path = ROOT / "cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots" / config["model_revision"]
    manifest = {"inputs_sha256": sha(directory / "inputs.json"), "protocol_sha256": data["protocol_sha256"],
                "encoder_script_sha256": sha(Path(__file__)), "model_id": config["model_id"],
                "model_revision": config["model_revision"], "weights_sha256": sha(path / "model.safetensors"),
                "pooling": config["pooling"], "torch": torch.__version__, "device": "cpu", "n_sequences": len(data["records"]) + 1,
                "customer_prediction_generated": False}
    if (directory / "features.npz").exists():
        existing = json.loads((directory / "encoding_manifest.json").read_text(encoding="utf-8"))
        expected = dict(existing); expected.pop("features_sha256"); expected.pop("dimension")
        if expected != manifest or sha(directory / "features.npz") != existing["features_sha256"]:
            raise ValueError("Existing encoding has a different provenance or hash")
        print("Existing frozen real ESM features verified; no encoding rerun.", flush=True)
        return
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).eval()
    model.requires_grad_(False)
    sequences = [r["sequence"] for r in data["records"]] + [data["challenge"]["sequence"]]
    vectors = []
    with torch.inference_mode():
        for i, sequence in enumerate(sequences):
            tokens = tokenizer(sequence, return_tensors="pt", return_special_tokens_mask=True)
            special = tokens.pop("special_tokens_mask")[0].bool()
            hidden = model(**tokens).last_hidden_state[0]
            selected = hidden[~special & tokens["attention_mask"][0].bool()]
            if len(selected) != len(sequence):
                raise ValueError("Tokenizer residue count mismatch; refusing silent truncation")
            vectors.append(selected.mean(0).float().cpu().numpy())
            if (i + 1) % 40 == 0 or i == len(sequences) - 1:
                print(f"Encoded {i+1}/{len(sequences)} actual sequences", flush=True)
    array = np.stack(vectors)
    if array.shape[1] != 480 or not np.isfinite(array).all():
        raise ValueError("Invalid ESM vectors")
    np.savez_compressed(directory / "features.npz", X=array[:-1], challenge=array[-1:])
    manifest.update(dimension=480, features_sha256=sha(directory / "features.npz"))
    freeze(directory / "encoding_manifest.json", manifest)
    print(json.dumps({"encoded": len(sequences), "dimension": 480, "device": "cpu"}), flush=True)


def composition(sequences):
    import numpy as np
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    return np.asarray([[s.count(aa) / len(s) for aa in alphabet] + [np.log(len(s))] for s in sequences], dtype=np.float32)


def fit_head(X, y, train, val, config, seed, *, shuffled=False):
    import numpy as np
    import torch
    from psbinder.product.sequence_model import SequenceHead
    torch.manual_seed(seed)
    mean, std = X[train].mean(0), X[train].std(0)
    std = np.maximum(std, 1e-6)
    features = torch.tensor((X - mean) / std, dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.float32)
    train_labels = labels[train].clone()
    if shuffled:
        permutation = np.random.default_rng(seed + 1000).permutation(len(train))
        train_labels = train_labels[permutation]
    model = SequenceHead(X.shape[1], config["hidden_dim"], config["dropout"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best_loss, best_state, stale, best_epoch, history = float("inf"), None, 0, 0, []
    for epoch in range(config["max_epochs"]):
        model.train()
        order = torch.randperm(len(train))
        for start in range(0, len(order), config["batch_size"]):
            positions = order[start:start + config["batch_size"]]
            loss = loss_fn(model(features[train[positions]]), train_labels[positions])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(features[val]), labels[val]))
        history.append(val_loss)
        if val_loss < best_loss - config["early_stopping_min_delta"]:
            best_loss, stale, best_epoch = val_loss, 0, epoch + 1
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= config["early_stopping_patience"]:
            break
    if best_state is None:
        raise ValueError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    model.task_trained = True
    scores = model.predict(features).cpu().numpy()
    return model, mean, std, scores, {"seed": seed, "best_epoch": best_epoch, "validation_BCE": best_loss,
                                   "epochs_run": len(history), "validation_history": history}


def metrics(y, scores):
    import numpy as np
    from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, matthews_corrcoef
    return {"AUROC": float(roc_auc_score(y, scores)), "AUPRC": float(average_precision_score(y, scores)),
            "balanced_accuracy_at_0.5": float(balanced_accuracy_score(y, np.asarray(scores) >= 0.5)),
            "MCC_at_0.5": float(matthews_corrcoef(y, np.asarray(scores) >= 0.5))}


def fit(directory: Path, data: dict) -> None:
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from sklearn.metrics import roc_auc_score
    if (directory / "fit_started.json").exists():
        raise ValueError("Fit already started: no automatic retraining or test-driven retries")
    enc = json.loads((directory / "encoding_manifest.json").read_text(encoding="utf-8"))
    if enc["inputs_sha256"] != sha(directory / "inputs.json") or enc["features_sha256"] != sha(directory / "features.npz"):
        raise ValueError("Encoding/input hash mismatch")
    config = data["protocol"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    freeze(directory / "fit_started.json", {"protocol_sha256": data["protocol_sha256"], "inputs_sha256": sha(directory / "inputs.json"),
        "runner_sha256": sha(Path(__file__)), "head_sha256": sha(ROOT / "src/psbinder/product/sequence_model.py"),
        "encoding_manifest_sha256": sha(directory / "encoding_manifest.json"), "torch": torch.__version__,
        "test_not_used_for_selection": True, "challenge_not_used_for_selection": True})
    X = np.load(directory / "features.npz")["X"]
    y = np.asarray([r["label"] for r in data["records"]], dtype=np.float32)
    indices = {split: np.asarray([i for i, r in enumerate(data["records"]) if r["split"] == split]) for split in ("train", "val", "test")}
    aa = composition([r["sequence"] for r in data["records"]])
    scores_by_model, histories = {}, {}
    for name, features, shuffled in (("ESM_MLP", X, False), ("composition_MLP", aa, False), ("shuffled_train_labels", X, True)):
        predictions, histories[name] = [], []
        for seed in config["seeds"]:
            model, mean, std, scores, history = fit_head(features, y, indices["train"], indices["val"], config, seed, shuffled=shuffled)
            save_file({key: value.contiguous() for key, value in model.state_dict().items()}, directory / f"{name}_seed{seed}.safetensors")
            np.savez_compressed(directory / f"{name}_seed{seed}_scaler.npz", mean=mean, std=std)
            predictions.append(scores)
            histories[name].append(history)
            print(f"Fitted {name} seed={seed}; selected epoch={history['best_epoch']} using validation only", flush=True)
        scores_by_model[name] = np.mean(predictions, axis=0)
    scores_by_model["train_prevalence"] = np.full(len(y), y[indices["train"]].mean())
    test = indices["test"]
    test_y = y[test]
    evaluated = {name: metrics(test_y, scores[test]) for name, scores in scores_by_model.items()}
    rng = np.random.default_rng(config["bootstrap_seed"])
    # Resample whole homogeneous sequence groups within each class. Current frozen
    # data happen to have one member/group; retain group-aware mechanics regardless.
    group_rows = {}
    for local, global_i in enumerate(test):
        group_rows.setdefault(data["records"][global_i]["group"], []).append(local)
    pools = {label: sorted(g for g, idx in group_rows.items() if int(test_y[idx[0]]) == label) for label in (0, 1)}
    boots = {name: [] for name in scores_by_model}
    deltas = []
    for _ in range(config["bootstrap_replicates"]):
        picked = [i for label in (0, 1) for g in rng.choice(pools[label], size=len(pools[label]), replace=True) for i in group_rows[g]]
        values = {name: float(roc_auc_score(test_y[picked], scores[test][picked])) for name, scores in scores_by_model.items()}
        for name, value in values.items():
            boots[name].append(value)
        deltas.append(values["ESM_MLP"] - values["composition_MLP"])
    for name, samples in boots.items():
        evaluated[name]["AUROC_bootstrap_95CI"] = np.quantile(samples, [0.025, 0.975]).tolist()
    delta_ci = np.quantile(deltas, [0.025, 0.975]).tolist()
    signal = evaluated["ESM_MLP"]["AUROC"] >= 0.70 and evaluated["ESM_MLP"]["AUROC_bootstrap_95CI"][0] > 0.5
    gain = delta_ci[0] > 0
    result = {"protocol_id": config["protocol_id"], "protocol_sha256": data["protocol_sha256"], "fit_started_sha256": sha(directory / "fit_started.json"),
        "split_counts": data["split_counts"], "metrics": evaluated, "ESM_minus_composition_AUROC_95CI": delta_ci,
        "proxy_signal_gate_passed": signal, "representation_gain_gate_passed": gain,
        "particle_adsorption_validated": False, "common_microplastics_validated": False,
        "challenge_inspected": False, "task": config["endpoint"], "score_is_adsorption_probability": False,
        "histories": histories, "model_sha256": {p.name: sha(p) for p in sorted(directory.glob("*.safetensors"))},
        "scaler_sha256": {p.name: sha(p) for p in sorted(directory.glob("*_scaler.npz"))},
        "test_predictions": [{"id": data["records"][i]["id"], "label": int(y[i]),
            **{name: float(scores[i]) for name, scores in scores_by_model.items()}} for i in test],
        "limitations": ["weak controls rather than verified nonbinders", "one compilation and unavailable original library IDs",
            "32 held-out peptides; bootstrap covers sample variation, not domain shift", "peptide plate task not whole-protein particle adsorption"]}
    freeze(directory / "results.json", result)
    print(json.dumps({"test_metrics": evaluated, "proxy_signal": signal, "representation_gain": gain}, ensure_ascii=True), flush=True)


def challenge(directory: Path, data: dict) -> None:
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from psbinder.product.sequence_model import SequenceHead
    if (directory / "challenge.json").exists():
        print("Challenge already inspected; use frozen challenge.json. No score-based rerun.")
        return
    results = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    enc = json.loads((directory / "encoding_manifest.json").read_text(encoding="utf-8"))
    if enc["features_sha256"] != sha(directory / "features.npz"):
        raise ValueError("Features changed")
    started = json.loads((directory / "fit_started.json").read_text(encoding="utf-8"))
    if results["fit_started_sha256"] != sha(directory / "fit_started.json") or started["head_sha256"] != sha(ROOT / "src/psbinder/product/sequence_model.py"):
        raise ValueError("Task provenance changed")
    config = data["protocol"]
    features = np.load(directory / "features.npz")["challenge"]
    per_seed = []
    torch.set_num_threads(1)
    for seed in config["seeds"]:
        weights = directory / f"ESM_MLP_seed{seed}.safetensors"
        if results["model_sha256"][weights.name] != sha(weights):
            raise ValueError("Task weights changed")
        scaler_path = directory / f"ESM_MLP_seed{seed}_scaler.npz"
        if results["scaler_sha256"][scaler_path.name] != sha(scaler_path):
            raise ValueError("Training scaler changed")
        scaler = np.load(scaler_path)
        model = SequenceHead(480, config["hidden_dim"], config["dropout"])
        model.load_state_dict(load_file(weights))
        model.task_trained = True
        per_seed.append(float(model.predict(torch.tensor((features - scaler["mean"]) / scaler["std"], dtype=torch.float32))[0]))
    score = float(np.mean(per_seed))
    lengths = [len(r["sequence"]) for r in data["records"]]
    freeze(directory / "challenge.json", {"challenge": data["challenge"], "results_sha256": sha(directory / "results.json"),
        "ensemble_proxy_score": score, "per_seed_proxy_scores": per_seed,
        "threshold": config["classification_threshold"], "positive_tendency": score >= config["classification_threshold"],
        "proxy_signal_gate_passed": results["proxy_signal_gate_passed"],
        "representation_gain_gate_passed": results["representation_gain_gate_passed"],
        "training_length_range": [min(lengths), max(lengths)], "query_length": len(data["challenge"]["sequence"]),
        "outside_training_length_range": not min(lengths) <= len(data["challenge"]["sequence"]) <= max(lengths),
        "interpretation": "retrospective extrapolation of a PS-selection proxy; not calibrated adsorption or particle validation",
        "success_claim_permitted": False})
    print(json.dumps({"ensemble_proxy_score": score, "positive_tendency": score >= config["classification_threshold"],
        "proxy_signal_gate_passed": results["proxy_signal_gate_passed"], "particle_validated": False}), flush=True)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["encode", "fit", "challenge"])
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs/sequence_ps_v1/run01")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    data = load_inputs(args.run_dir)
    {"encode": encode, "fit": fit, "challenge": challenge}[args.stage](args.run_dir, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
