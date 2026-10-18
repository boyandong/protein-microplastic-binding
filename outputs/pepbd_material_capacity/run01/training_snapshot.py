"""Frozen-encoder, conditional latent simulation pilot. Explicitly authorised local run."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from pepbd_delta_prepare import digest, freeze


def inputs(directory):
    data = json.loads((directory / "inputs.json").read_text(encoding="utf-8"))
    if data["gate"] != "GO_LOCAL_SIMULATION_PILOT":
        raise ValueError("Data gate not passed")
    if digest(ROOT / "config/pepbd_delta_pilot_v1.json") != data["protocol_sha256"]:
        raise ValueError("Protocol changed")
    for path, source in data["sources"].items():
        if digest(ROOT / path) != source["sha256"]:
            raise ValueError("Raw data changed: " + path)
    return data


def encode(directory, data):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    if (directory / "encoding_manifest.json").exists():
        raise ValueError("Encoding already frozen; do not repeat encoding")
    config = data["protocol"]
    checkpoint = ROOT / "cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots" / config["revision"]
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model, loading = AutoModel.from_pretrained(checkpoint, local_files_only=True, add_pooling_layer=False, output_loading_info=True)
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        raise ValueError("Pretrained encoder has missing or mismatched parameters")
    model.eval().requires_grad_(False)
    sequences = [r["sequence"] for r in data["records"]]
    recovered = (directory / "features.npz").exists()
    if recovered:
        if not (directory / "encode_runner_snapshot.py").exists():
            raise ValueError("Incomplete features without encoder source snapshot")
        tokens = np.load(directory / "features.npz")["tokens"]
        print("Finalising completed features after metadata serialisation error; no encoding or fitting repeated", flush=True)
    else:
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(sequences), 32):
                batch = sequences[start:start+32]
                batch_tokens = tokenizer(batch, return_tensors="pt", padding=True, return_special_tokens_mask=True)
                special = batch_tokens.pop("special_tokens_mask").bool()
                hidden = model(**batch_tokens).last_hidden_state
                for i, sequence in enumerate(batch):
                    residues = hidden[i][~special[i] & batch_tokens["attention_mask"][i].bool()]
                    if len(residues) != len(sequence):
                        raise ValueError("Residue count mismatch")
                    vectors.append(residues.float().cpu().numpy())
                if start % 256 == 0:
                    print(f"Encoded {min(start+32,len(sequences))}/{len(sequences)}", flush=True)
        tokens = np.stack(vectors)
    if tokens.shape != (len(sequences), 12, 480) or not np.isfinite(tokens).all():
        raise ValueError("Unexpected real ESM feature tensor")
    if not recovered:
        np.savez_compressed(directory / "features.npz", tokens=tokens)
        (directory / "encode_runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    freeze(directory / "encoding_manifest.json", {"inputs_sha256": digest(directory / "inputs.json"),
        "runner_sha256": digest(directory / "encode_runner_snapshot.py"), "manifest_writer_sha256": digest(Path(__file__)),
        "metadata_export_recovered_before_fitting": recovered, "features_sha256": digest(directory / "features.npz"),
        "encoder": config["encoder"], "revision": config["revision"], "weights_sha256": digest(checkpoint / "model.safetensors"),
        "shape": list(tokens.shape), "torch": torch.__version__, "device": "cpu", "pooler_used": False,
        "missing_keys": sorted(loading.get("missing_keys", [])), "unexpected_keys": sorted(loading.get("unexpected_keys", []))})
    print(json.dumps({"encoded_shape": list(tokens.shape), "feature_bytes": (directory / "features.npz").stat().st_size}), flush=True)


def arrays(directory, data):
    import numpy as np
    records = data["records"]
    material = np.asarray([data["protocol"]["materials"].index(r["material"]) for r in records], dtype=np.int64)
    y = np.asarray([r["target"] for r in records], dtype=np.float32)
    index = {r["id"]: i for i, r in enumerate(records)}
    pairs = np.asarray([[index[p["a"]], index[p["b"]]] for p in data["pairs"]], dtype=np.int64)
    split = {s: np.asarray([i for i,r in enumerate(records) if r["split"] == s]) for s in ("train", "val", "test")}
    pair_split = {s: np.asarray([i for i,p in enumerate(data["pairs"]) if p["split"] == s]) for s in ("train", "val", "test")}
    raw_tokens = np.load(directory / "features.npz")["tokens"]
    feature_mean, feature_std = raw_tokens[split["train"]].mean((0,1)), raw_tokens[split["train"]].std((0,1))
    feature_std = np.maximum(feature_std, 1e-6)
    tokens = (raw_tokens - feature_mean) / feature_std
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    aa = np.asarray([[r["sequence"].count(c) / 12 for c in alphabet] for r in records], dtype=np.float32)[:, None, :]
    aa_mean, aa_std = aa[split["train"]].mean((0,1)), np.maximum(aa[split["train"]].std((0,1)), 1e-6)
    aa = (aa-aa_mean) / aa_std
    target_mean = np.asarray([y[split["train"]][material[split["train"]] == m].mean() for m in range(4)], dtype=np.float32)
    target_std = np.asarray([max(float(y[split["train"]][material[split["train"]] == m].std()),1e-6) for m in range(4)], dtype=np.float32)
    target = (y-target_mean[material])/target_std[material]
    normalisation = dict(feature_mean=feature_mean, feature_std=feature_std, aa_mean=aa_mean, aa_std=aa_std,
                         target_mean=target_mean, target_std=target_std)
    return tokens, aa, material, target, pairs, split, pair_split, normalisation


def fit_one(features, material, target, pairs, split, pair_split, config, seed, global_encoder, use_delta):
    import numpy as np
    import torch
    from psbinder.product.pepbd_delta_model import InteractionHead
    torch.manual_seed(seed)
    model = InteractionHead(features.shape[-1], state_dim=config["state_dim"], material_dim=config["material_dim"],
                            global_encoder=global_encoder, dropout=config["dropout"])
    X = torch.tensor(features, dtype=torch.float32)
    M = torch.tensor(material, dtype=torch.long)
    Y = torch.tensor(target, dtype=torch.float32)
    train = torch.tensor(split["train"], dtype=torch.long)
    val = torch.tensor(split["val"], dtype=torch.long)
    train_pairs = torch.tensor(pairs[pair_split["train"]], dtype=torch.long)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    huber = torch.nn.HuberLoss(delta=1.0, reduction="none")
    weights = torch.tensor([len(train)/(4*sum(material[split["train"]]==m)) for m in range(4)], dtype=torch.float32)
    pair_materials = material[pairs[pair_split["train"],0]]
    pair_weights = torch.tensor([len(train_pairs)/(4*sum(pair_materials==m)) for m in range(4)], dtype=torch.float32)
    best, best_state, stale, history, best_epoch = float("inf"), None, 0, [], 0
    for epoch in range(config["max_epochs"]):
        model.train()
        order = train[torch.randperm(len(train))]
        for start in range(0,len(order),config["batch_size"]):
            ii = order[start:start+config["batch_size"]]
            loss = (huber(model(X[ii],M[ii]),Y[ii]) * weights[M[ii]]).mean()
            if use_delta:
                pp = train_pairs[torch.randint(len(train_pairs),(config["batch_size"],))]
                a,b = pp[:,0],pp[:,1]
                change = model(X[b],M[b])-model(X[a],M[a])
                loss = loss + config["delta_loss_weight"]*(huber(change,Y[b]-Y[a])*pair_weights[M[a]]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            predicted = model(X[val],M[val])
            vv = huber(predicted,Y[val])
            score = float(torch.stack([vv[M[val]==m].mean() for m in range(4)]).mean())
        history.append(score)
        if score < best-config["min_delta"]:
            best, best_epoch, stale = score, epoch+1, 0
            best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= config["patience"]:
            break
    if best_state is None:
        raise ValueError("No valid checkpoint")
    model.load_state_dict(best_state)
    model.task_trained = True
    predictions = []
    for start in range(0,len(X),128):
        predictions.append(model.predict(X[start:start+128], M[start:start+128]).numpy())
    return model, np.concatenate(predictions), {"seed": seed, "selected_epoch": best_epoch, "validation_loss": best,
                                              "epochs": len(history), "validation_history": history}


def direction(predicted, target):
    import numpy as np
    return np.where(np.abs(predicted) <= 1e-8, 0.5, (predicted*target > 0).astype(float))


def evaluate(data, target, material, pairs, split, pair_split, predictions):
    import numpy as np
    from scipy.stats import spearmanr
    config = data["protocol"]
    rr, pp = split["test"], pair_split["test"]
    pair_m = material[pairs[pp,0]]
    expected = target[pairs[pp,1]]-target[pairs[pp,0]]
    correct, errors, report = {}, {}, {}
    for name, scores in predictions.items():
        delta = scores[pairs[pp,1]]-scores[pairs[pp,0]]
        correct[name] = direction(delta, expected)
        errors[name] = np.abs(scores[rr]-target[rr])
        per_material = {}
        for m, material_name in enumerate(config["materials"]):
            mask = material[rr] == m
            correlation = float(spearmanr(target[rr][mask],scores[rr][mask]).statistic)
            per_material[material_name] = {"pair_direction_accuracy": float(correct[name][pair_m==m].mean()),
                "standardised_MAE": float(errors[name][mask].mean()), "Spearman": correlation if np.isfinite(correlation) else None}
        report[name] = {"per_material": per_material, "pair_direction_accuracy": float(np.mean([v["pair_direction_accuracy"] for v in per_material.values()])),
                        "standardised_MAE": float(np.mean([v["standardised_MAE"] for v in per_material.values()]))}
    groups = sorted({data["records"][i]["group"] for i in rr})
    group_idx = {g:i for i,g in enumerate(groups)}
    row_group = np.asarray([group_idx[data["records"][i]["group"]] for i in rr])
    pair_group = np.asarray([group_idx[data["pairs"][i]["group"]] for i in pp])
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    comparisons = {"delta_minus_absolute": [], "global_minus_mean": [], "global_minus_composition": []}
    primary_ci = {name: [] for name in predictions}
    for _ in range(config["bootstrap"]["replicates"]):
        counts = np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))
        rw,pw = counts[row_group],counts[pair_group]
        if any(pw[pair_m==m].sum()==0 or rw[material[rr]==m].sum()==0 for m in range(4)):
            continue
        values = {name: float(np.mean([np.average(correct[name][pair_m==m],weights=pw[pair_m==m]) for m in range(4)])) for name in predictions}
        for name,value in values.items():
            primary_ci[name].append(value)
        comparisons["delta_minus_absolute"].append(values["ESM_global_absolute_delta"]-values["ESM_global_absolute"])
        comparisons["global_minus_mean"].append(values["ESM_global_absolute"]-values["ESM_mean_absolute"])
        comparisons["global_minus_composition"].append(values["ESM_global_absolute"]-values["composition_absolute"])
    for name, values in primary_ci.items():
        report[name]["primary_bootstrap_95CI"] = np.quantile(values,[.025,.975]).tolist() if values else None
    cis = {name: np.quantile(values,[.025,.975]).tolist() if values else None for name,values in comparisons.items()}
    main, absolute = report["ESM_global_absolute_delta"],report["ESM_global_absolute"]
    gain = main["pair_direction_accuracy"]-absolute["pair_direction_accuracy"]
    degradation = main["standardised_MAE"]/max(absolute["standardised_MAE"],1e-8)-1
    complete = len(comparisons["delta_minus_absolute"]) >= .95*config["bootstrap"]["replicates"]
    return {"models": report, "paired_primary_gain_95CI": cis, "valid_bootstrap_replicates": len(comparisons["delta_minus_absolute"]),
        "delta_gain": gain, "MAE_relative_degradation": degradation,
        "delta_signal_gate_passed": bool(complete and gain>=.03 and cis["delta_minus_absolute"][0]>0 and degradation<=.05),
        "global_encoder_gate_passed": bool(complete and cis["global_minus_mean"][0]>0),
        "ESM_global_beats_composition": bool(complete and cis["global_minus_composition"][0]>0),
        "test_sequences": len(rr), "test_pairs": len(pp), "test_components": len(groups),
        "real_adsorption_validated": False, "C0HKC5_scored": False, "causal_mechanism_demonstrated": False}


def fit(directory, data):
    import numpy as np
    import torch
    from safetensors.torch import save_file
    if (directory / "fit_started.json").exists():
        raise ValueError("Fit already started; no automatic test-driven reruns")
    enc = json.loads((directory / "encoding_manifest.json").read_text(encoding="utf-8"))
    if digest(directory / "features.npz") != enc["features_sha256"] or digest(directory / "inputs.json") != enc["inputs_sha256"]:
        raise ValueError("Frozen features or inputs changed")
    config = data["protocol"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model_path = ROOT / "src/psbinder/product/pepbd_delta_model.py"
    document = ROOT / "docs/product/PEPBD_DELTA_PILOT_PROTOCOL.md"
    freeze(directory / "fit_started.json", {"runner_sha256": digest(Path(__file__)), "model_sha256": digest(model_path),
        "protocol_sha256": data["protocol_sha256"], "protocol_document_sha256": digest(document),
        "inputs_sha256": digest(directory / "inputs.json"), "encoding_sha256": digest(directory / "encoding_manifest.json"),
        "torch": torch.__version__, "test_used_for_selection": False})
    for source, dest in ((Path(__file__),"fit_runner_snapshot.py"),(model_path,"model_snapshot.py"),(document,"protocol_snapshot.md")):
        (directory/dest).write_bytes(source.read_bytes())
    tokens,aa,material,target,pairs,split,pair_split,normalisation = arrays(directory,data)
    np.savez_compressed(directory / "normalisation.npz", **normalisation)
    histories, seeds, predictions = {}, {}, {}
    for name in config["models"]:
        feature = aa if name == "composition_absolute" else tokens
        global_encoder = name.startswith("ESM_global")
        delta = name.endswith("_delta")
        seeds[name],histories[name] = [],[]
        for seed in config["seeds"]:
            model, scores, history = fit_one(feature,material,target,pairs,split,pair_split,config,seed,global_encoder,delta)
            save_file({k:v.contiguous() for k,v in model.state_dict().items()}, directory / f"{name}_seed{seed}.safetensors")
            seeds[name].append(scores)
            histories[name].append(history)
            print(f"Fit {name} seed={seed} selected_epoch={history['selected_epoch']} using validation only",flush=True)
        predictions[name] = np.mean(seeds[name],axis=0)
    # All architecture/seed/checkpoint choices are now complete. Only now inspect test metrics.
    np.savez_compressed(directory / "predictions.npz", **{name:np.stack(values) for name,values in seeds.items()})
    results = evaluate(data,target,material,pairs,split,pair_split,predictions)
    results.update(protocol_id=config["protocol_id"], histories=histories, fit_started_sha256=digest(directory / "fit_started.json"),
        normalisation_sha256=digest(directory / "normalisation.npz"), predictions_sha256=digest(directory / "predictions.npz"),
        checkpoint_sha256={p.name:digest(p) for p in sorted(directory.glob("*.safetensors"))})
    freeze(directory / "results.json", results)
    print(json.dumps({k:v for k,v in results.items() if k not in ("histories","checkpoint_sha256")},ensure_ascii=True),flush=True)


def main():
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,"reconfigure"):
            stream.reconfigure(encoding="utf-8",errors="backslashreplace")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["encode","fit"])
    parser.add_argument("--run-dir",type=Path,default=ROOT/"outputs/pepbd_delta_pilot/run01")
    args=parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY","1")
    data=inputs(args.run_dir)
    {"encode":encode,"fit":fit}[args.stage](args.run_dir,data)


if __name__=="__main__":
    main()
