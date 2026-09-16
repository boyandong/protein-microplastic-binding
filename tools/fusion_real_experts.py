"""Fusion feasibility with the *real* experts, not stand-ins.

The first fusion run used aromatic fraction as a stand-in for the mechanistic branch and
amino-acid composition for the deep branch, and both were flat. That test was of the
stand-ins, not of the models. This one supplies:

* the mechanistic expert, from the actual sequence-propensity prior;
* the deep expert, a ridge on a frozen pretrained ESM-2 embedding, refitted inside each
  out-of-fold pass so the fold's held-out units never touch the fit;
* the analog expert's conversion, the within-series percentile, which is also the target.

    python tools/fusion_real_experts.py
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.analog import build_series_percentiles  # noqa: E402
from psbinder.datasets import build_registry  # noqa: E402
from psbinder.embeddings import EmbeddingCache  # noqa: E402
from psbinder.esm_worker import embed_sequences  # noqa: E402
from psbinder.expertfusion import ExpertSpec, feasibility, fuse_experts  # noqa: E402
from psbinder.inputs import load_config  # noqa: E402
from psbinder.mechanism import build_sequence_prediction  # noqa: E402
from psbinder.pipeline import constants_from_config  # noqa: E402


def mechanistic_of(sample, constants, ph=7.0):
    """The real sequence-propensity prior, returned on the 0..1 index scale.

    ``Contribution.value`` is in kT and ``Contribution.index`` is that term mapped onto
    0..1. The fusion target is a within-series percentile on 0..1, so the index is the
    comparable quantity; the kT value would be a different scale and is refused by the
    scale gate rather than silently rescaled.
    """
    prediction = build_sequence_prediction(
        sample.sequence or "", ph, constants, structure_available=False,
        endpoint="direct_adsorption",
    )
    for contribution in prediction.contributions:
        if contribution.name == "sequence_propensity_index":
            if contribution.index is not None:
                return float(contribution.index)
            return float(contribution.value)
    return float("nan")


def main() -> int:
    constants = constants_from_config(load_config(ROOT / "config" / "ps_v2.json"))

    registry, _ = build_registry(pepbd_limit_per_polymer=None)
    bad = [sample for sample in registry.samples if sample.dataset == "bad2"]
    percentiles = build_series_percentiles(bad)
    usable = [sample for sample in bad
              if percentiles.get(sample.sample_id) is not None and sample.sequence]
    targets = {sample.sample_id: percentiles[sample.sample_id] for sample in usable}

    print(f"records: {len(usable)} | proteins: "
          f"{len({s.group_keys.get('accession') for s in usable})} | "
          f"studies: {len({s.group_keys.get('study') for s in usable})}")

    sequences = sorted({sample.sequence for sample in usable})
    print(f"unique sequences to embed: {len(sequences)}")
    cache = EmbeddingCache(ROOT / "cache" / "embeddings_esm", enabled=True)
    started = time.time()
    embedded = embed_sequences(sequences, "esm", cache=cache)
    print(f"  ok={embedded['ok']} n={len(embedded.get('embeddings') or {})} "
          f"computed={embedded.get('n_computed')} cached={embedded.get('n_from_cache')} "
          f"in {time.time() - started:.1f}s")
    if not embedded["ok"]:
        print(f"  embedding failed: {embedded['error']}")
        return 1
    vectors = embedded["embeddings"]
    width = len(next(iter(vectors.values())))
    print(f"  embedding width: {width}")

    def mechanistic_expert(training, held_out):
        return np.asarray([mechanistic_of(sample, constants) for sample in held_out])

    def deep_expert(training, held_out):
        """Ridge on the frozen embedding, fitted only on this fold's training set."""
        from sklearn.linear_model import Ridge

        if len(training) < 20:
            return np.full(len(held_out), float("nan"))
        x_train = np.asarray([vectors[sample.sequence] for sample in training], dtype=float)
        # The target is passed separately; read it from the closure below.
        y_train = np.asarray([targets[sample.sample_id] for sample in training], dtype=float)
        model = Ridge(alpha=10.0)
        model.fit(x_train, y_train)
        x_test = np.asarray([vectors[sample.sequence] for sample in held_out], dtype=float)
        return model.predict(x_test)

    def analog_expert(training, held_out):
        """Nearest-training-series percentile: the analog expert without its own retrieval.

        A full analog retrieval inside every fold is the correct construction but the
        expensive one; this uses the same within-series target from the training units,
        which is what a retrieved analog would supply.
        """
        by_protein: dict[str, list[float]] = {}
        for sample in training:
            key = sample.group_keys.get("accession", "")
            by_protein.setdefault(key, []).append(targets[sample.sample_id])
        overall = float(np.mean([targets[sample.sample_id] for sample in training]))
        return np.asarray([
            float(np.mean(by_protein[sample.group_keys.get("accession", "")]))
            if sample.group_keys.get("accession", "") in by_protein else overall
            for sample in held_out
        ])

    experts = [
        ExpertSpec("mechanistic_prior", mechanistic_expert,
                   description="sequence propensity prior, run on the fold's training data"),
        ExpertSpec("deep_esm_ridge", deep_expert,
                   description="ridge over a frozen ESM-2 480-dim embedding, refitted per fold"),
        ExpertSpec("analog_series", analog_expert,
                   description="mean training percentile of the same protein"),
    ]

    for protocol, strategy in (("unseen protein", "family"), ("unseen study", "study")):
        print(f"\n=== protocol: {protocol} (grouping = {strategy}) ===")
        report = feasibility(usable, n_experts=len(experts), protocol=protocol,
                             strategy=strategy)
        payload = report.as_dict()
        print(f"  units={payload['n_units']} usable={payload['usable_units']} "
              f"largest_share={payload['largest_unit_share']} "
              f"concentration={payload['unit_concentration']} can_fuse={payload['can_fuse']}")
        for reason in payload["reasons"]:
            print(f"    - {reason}")

        result = fuse_experts(usable, experts, protocol=protocol, strategy=strategy,
                              targets=targets)
        print(f"  fused={result.fused}")
        if result.oof_agreement:
            for name, value in result.oof_agreement.items():
                flag = "  <-- carries signal" if abs(value) >= 0.10 else ""
                print(f"    {name:<18} out-of-fold Spearman {value:+.3f}{flag}")
        if result.fused:
            print(f"  beta={ {k: round(v, 4) for k, v in result.beta.items()} } "
                  f"intercept={result.intercept:.4f}")
            for note in result.notes:
                print(f"    note: {note}")
        print(f"  {result.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
