"""Compare P v2 against the recorded QMAP Split-0 FiLM baselines."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from qmap import DBAASPDataset

from extract_p_v2_bank import extract_ea_bank_v2

AMP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AMP_ROOT))

from evaluate_mvp import TASKS, evaluate_modification_pairs, regression_metrics
from models import fit_predict_film_ensemble


ARM = "P-v2-FiLM"
BASELINES = ("ESM2-FiLM", "P-World-FiLM")
SEEDS = (0, 1, 2)
PROCESSED = AMP_ROOT / "ea_data" / "processed"
RESULTS = AMP_ROOT / "p_pretrain" / "results"


def aligned_embeddings(ids: np.ndarray, samples_by_id: dict) -> tuple[np.ndarray, int]:
    peptides = pd.read_parquet(PROCESSED / "ea_peptides.parquet", columns=["qmap_dbaasp_id"])
    known_ids = peptides["qmap_dbaasp_id"] >= 0
    id_to_row = pd.Series(peptides.index[known_ids], index=peptides.loc[known_ids, "qmap_dbaasp_id"])
    if not id_to_row.index.is_unique or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected one row per QMAP ID in each input")
    matched = id_to_row.reindex(ids)
    have_bank = matched.notna().to_numpy()
    with np.load(PROCESSED / "ea_z_p_v2.npz", allow_pickle=False) as data:
        bank = data["Z_p"]
    if bank.shape != (len(peptides), 256):
        raise ValueError(f"Unexpected E/A embedding bank shape: {bank.shape}")
    embeddings = np.empty((len(ids), bank.shape[1]), dtype=np.float32)
    embeddings[have_bank] = bank[matched[have_bank].to_numpy(dtype=np.int64)]

    missing_ids = ids[~have_bank]
    if len(missing_ids):
        records = []
        for pid in missing_ids:
            sample = samples_by_id[int(pid)]
            bonds = sample.bonds or []
            records.append({
                "qmap_dbaasp_id": int(pid),
                "sequence": sample.sequence,
                "nterm_mod": sample.nterminal,
                "cterm_mod": sample.cterminal,
                "n_dsb_bonds": sum(bond.bond_type == "DSB" for bond in bonds),
                "n_amd_bonds": sum(bond.bond_type == "AMD" for bond in bonds),
            })
        print(f"Encoding {len(records)} QMAP IDs absent from the E/A bank", flush=True)
        with tempfile.TemporaryDirectory(prefix="v2_film_", dir=RESULTS) as temporary:
            directory = Path(temporary)
            missing_pq = directory / "peptides.parquet"
            pd.DataFrame(records).to_parquet(missing_pq, index=False)
            zp_path, _ = extract_ea_bank_v2(
                AMP_ROOT / "p_pretrain" / "checkpoints" / "p_v2_encoder_best.pt",
                missing_pq,
                AMP_ROOT / "ea_data" / "raw" / "dbaasp_cards.sqlite",
                directory,
            )
            with np.load(zp_path, allow_pickle=False) as data:
                embeddings[~have_bank] = data["Z_p"]
    if not np.isfinite(embeddings).all():
        raise ValueError("The aligned P v2 embeddings contain non-finite values")
    return embeddings, len(missing_ids)


def main() -> None:
    output = RESULTS / "downstream_eval_p_v2_film.json"
    if output.exists():
        raise FileExistsError(output)
    with (RESULTS / "downstream_eval.json").open(encoding="utf-8") as file:
        previous = json.load(file)["qmap_split0"]
    with np.load(AMP_ROOT / "cache" / "qmap_amp_features.npz", allow_pickle=False) as data:
        train = np.flatnonzero(data["train_mask_0"])
        test = data["test_idx_0"]
        ids = data["ids"]
        target = data["y_log10"]
        canonical = data["is_canonical_linear_unmod"][test]

    counts = {"n_train": len(train), "n_test": len(test), "n_canon_test": int(canonical.sum())}
    if np.intersect1d(train, test).size or any(previous[k] != v for k, v in counts.items()):
        raise ValueError("Current QMAP cohort differs from the recorded Split-0 comparison")
    selection = np.concatenate((train, test))
    samples_by_id = {int(sample.id): sample for sample in DBAASPDataset()}
    features, n_encoded = aligned_embeddings(ids[selection], samples_by_id)
    x_train, x_test = features[:len(train)], features[len(train):]
    y_train, y_test = target[train], target[test]
    output_data = {
        **counts,
        "seeds": list(SEEDS),
        "n_reused_ea_embeddings": len(selection) - n_encoded,
        "n_extracted_qmap_embeddings": n_encoded,
        "recorded_baselines": "p_pretrain/results/downstream_eval.json#qmap_split0",
    }

    print("Fitting full-pool FiLM", flush=True)
    predictions = fit_predict_film_ensemble(x_train, y_train, x_test, seeds=SEEDS)
    for key, mask in (("full_pool", np.ones(len(test), dtype=bool)), ("canonical_unmodified_linear", canonical)):
        output_data[key] = {name: previous[key][name] for name in BASELINES}
        output_data[key][ARM] = {
            task: regression_metrics(predictions.mean[mask, i], y_test[mask, i])
            for i, task in enumerate(TASKS)
        }
    pairs = evaluate_modification_pairs(samples_by_id, ids[test], y_test, {ARM: (predictions.mean, predictions.std)})
    for task, values in pairs.items():
        past = previous["mod_pairs"][task]
        if values["n_pairs"] != past["n_pairs"]:
            raise ValueError(f"Modification pair count differs for {task}")
        values["arms"].update({name: past["arms"][name] for name in BASELINES})
    output_data["mod_pairs"] = pairs

    rng = np.random.default_rng(1000)
    output_data["few_shot"] = {}
    for size in (200, 500, 1000):
        key = str(size)
        output_data["few_shot"][key] = {}
        for task_index in (0, 3):
            task = TASKS[task_index]
            print(f"Fitting few-shot FiLM, {size} rows, {task}", flush=True)
            valid = np.flatnonzero(np.isfinite(y_train[:, task_index]))
            selected = rng.choice(valid, size=min(size, len(valid)), replace=False)
            sub_y = np.full((len(selected), len(TASKS)), np.nan, dtype=np.float32)
            sub_y[:, task_index] = y_train[selected, task_index]
            pred = fit_predict_film_ensemble(x_train[selected], sub_y, x_test, seeds=SEEDS)
            output_data["few_shot"][key][task] = {name: previous["few_shot"][key][task][name] for name in BASELINES}
            output_data["few_shot"][key][task][ARM] = regression_metrics(pred.mean[:, task_index], y_test[:, task_index])

    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(output_data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.rename(output)
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
