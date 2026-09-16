#!/usr/bin/env python3
"""Audit the polymer/environment arms on the PLA corona data.

The question: `esm_plus_polymer` scored 0.809 against `esm_only` at 0.785, but the
polymer flag and all environment columns are constant across the pristine subset.
A constant block carries no information, so the difference must be either an
artefact of changing the model's input width, or a real signal that is hidden
somewhere. This script decides which.

Three controls, all on identical splits and identical seeds:

A. ``esm_only``                     baseline
B. ``esm_plus_zero_block``          the same extra WIDTH, all zeros: isolates
                                    "wider input changed the optimisation" from
                                    any information effect
C. ``esm_plus_polymer``             the real (constant) block

And separately, whether the pristine/photoaged surface state is encoded anywhere:

D. ``esm_plus_surface_state``       pristine vs photoaged as a feature, trained on
                                    both states and evaluated on held-out proteins
                                    within each state
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

for stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")

import numpy as np  # noqa: E402

from psbinder.datasplits import assign_splits  # noqa: E402
from psbinder.deepbranch import train_mlp  # noqa: E402
from psbinder.embeddings import EmbeddingCache  # noqa: E402
from psbinder.esm_worker import embed_sequences  # noqa: E402
from psbinder.evaluation import auroc, condition_features  # noqa: E402
from psbinder.pla_corona import load_pla_corona  # noqa: E402

REPEATS = 5


def main() -> int:
    samples, _report = load_pla_corona(cache_directory=ROOT / "cache/http")
    pristine = [s for s in samples if s.conditions.get("surface_state") == "pristine"]
    print(f"loaded {len(samples)} samples; pristine subset {len(pristine)}")

    cache = EmbeddingCache(ROOT / "cache" / "embeddings_esm", enabled=True)
    result = embed_sequences(sorted({s.sequence for s in pristine}), "esm", cache=cache)
    if not result["ok"]:
        print("embedding failed:", result["error"])
        return 1
    emb = result["embeddings"]
    X_esm = np.asarray([emb[s.sequence] for s in pristine], dtype=np.float64)
    labels = np.asarray([float(s.label) for s in pristine])

    # -- step 1: is the polymer/environment block actually constant? ----------
    conditions, names = condition_features(pristine)
    varying = [names[i] for i in range(conditions.shape[1])
               if len(np.unique(conditions[:, i])) > 1]
    print(f"\ncondition block: {conditions.shape[1]} columns")
    print(f"  varying columns : {varying or 'NONE'}")
    print("  -> a block with no varying column carries zero information")

    # -- step 2: is the surface state encoded anywhere? -----------------------
    states = sorted({s.conditions.get("surface_state") for s in samples})
    print(f"\nsurface states present in the source data: {states}")
    print(f"  condition feature names : {names}")
    print(f"  'surface_state' encoded : {'yes' if any('state' in n for n in names) else 'NO'}")

    # -- step 3: the three controls on identical splits -----------------------
    zero_block = np.zeros((len(pristine), conditions.shape[1]), dtype=np.float64)
    arms = {
        "A esm_only": X_esm,
        "B esm_plus_zero_block (same width, no information)": np.concatenate([X_esm, zero_block], axis=1),
        "C esm_plus_polymer (real constant block)": np.concatenate([X_esm, conditions], axis=1),
    }

    print(f"\nthree controls, identical splits and seeds, {REPEATS} repeats")
    print(f"  {'arm':<52} {'AUROC':>7} {'spread':>8}  width")
    collected = {}
    for name, features in arms.items():
        values = []
        for repeat in range(REPEATS):
            split = assign_splits(pristine, strategy="family", seed=2000 + repeat)
            train_idx = [i for i, s in enumerate(pristine)
                         if split.assignments.get(s.sample_id) == "train"]
            test_idx = [i for i, s in enumerate(pristine)
                        if split.assignments.get(s.sample_id) == "test"]
            if len(train_idx) < 10 or len(test_idx) < 5:
                continue
            head, _ = train_mlp(features[train_idx], labels[train_idx],
                                hidden_dim=16, epochs=400, seed=2000 + repeat)
            logits = head.forward(features[test_idx])
            value = auroc(labels[test_idx].tolist(), logits.tolist())
            if value is not None:
                values.append(value)
        collected[name] = values
        mean = float(np.mean(values)) if values else float("nan")
        spread = float(np.std(values)) if values else float("nan")
        print(f"  {name:<52} {mean:>7.3f} {spread:>8.3f}  {features.shape[1]}")

    # -- step 4: does the surface state carry signal? -------------------------
    # Train on BOTH states with the state flag present, then evaluate on held-out
    # proteins *within* each state. If the flag helps, the model is using it; if
    # the two states are indistinguishable even with the flag, it cannot.
    both = samples
    emb_all = embed_sequences(sorted({s.sequence for s in both}), "esm", cache=cache)
    if emb_all["ok"]:
        X_both = np.asarray([emb_all["embeddings"][s.sequence] for s in both], dtype=np.float64)
        y_both = np.asarray([float(s.label) for s in both])
        state_flag = np.asarray(
            [[1.0 if s.conditions.get("surface_state") == "photoaged" else 0.0] for s in both],
            dtype=np.float64,
        )
        print(f"\nsurface-state experiment: {len(both)} samples over both states")
        for label, features in (
            ("esm only", X_both),
            ("esm + surface state flag", np.concatenate([X_both, state_flag], axis=1)),
        ):
            values = []
            for repeat in range(REPEATS):
                split = assign_splits(both, strategy="family", seed=3000 + repeat)
                train_idx = [i for i, s in enumerate(both)
                             if split.assignments.get(s.sample_id) == "train"]
                test_idx = [i for i, s in enumerate(both)
                            if split.assignments.get(s.sample_id) == "test"]
                if len(train_idx) < 10 or len(test_idx) < 5:
                    continue
                head, _ = train_mlp(features[train_idx], y_both[train_idx],
                                    hidden_dim=16, epochs=400, seed=3000 + repeat)
                logits = head.forward(features[test_idx])
                value = auroc(y_both[test_idx].tolist(), logits.tolist())
                if value is not None:
                    values.append(value)
            mean = float(np.mean(values)) if values else float("nan")
            spread = float(np.std(values)) if values else float("nan")
            print(f"  {label:<28} AUROC {mean:.3f} +/- {spread:.3f}")

    # -- verdict --------------------------------------------------------------
    a = collected.get("A esm_only") or []
    b = collected.get("B esm_plus_zero_block (same width, no information)") or []
    c = collected.get("C esm_plus_polymer (real constant block)") or []
    print("\nVERDICT")
    if not varying:
        print("  the polymer/environment block contains no varying column, so it cannot")
        print("  carry information. Any AUROC difference between C and A is therefore")
        print("  attributable to the widened input changing the optimisation, not to material.")
        if b and c:
            diff_bc = abs(float(np.mean(b)) - float(np.mean(c)))
            print(f"  |B - C| = {diff_bc:.4f}: if the zero block reproduces the effect, that confirms it.")
    else:
        print(f"  varying columns exist ({varying}); the block may carry information, and the")
        print("  surface-state experiment above is the direct test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
