"""Run expert fusion on the real BAD 2.0 table, under two evaluation protocols.

The point of this script is to find out whether the three experts can be fused at all,
and the answer is expected to depend on which generalisation is being asked about.

    python tools/fusion_check.py
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.analog import build_series_percentiles  # noqa: E402
from psbinder.datasets import build_registry  # noqa: E402
from psbinder.expertfusion import ExpertSpec, feasibility, fuse_experts  # noqa: E402
from psbinder.features import global_features  # noqa: E402


def composition_feature(sample):
    return global_features(sample.sequence or "", 7.0)


def mechanistic_expert(training, held_out):
    """A one-parameter mechanistic rule: aromatic content, signed by net charge.

    Deliberately minimal. It is a stand-in for the mechanistic branch, not a claim that
    the real mechanistic model is one number.
    """
    values = []
    for sample in held_out:
        features = composition_feature(sample)
        score = features["aromatic_fraction"]
        values.append(score)
    return np.asarray(values, dtype=float)


def composition_expert(training, held_out):
    """A learned expert: ridge on amino-acid composition, trained on this fold."""
    from sklearn.linear_model import Ridge

    amino_acids = "ACDEFGHIKLMNPQRSTVWY"

    def vector(sample):
        sequence = (sample.sequence or "").upper()
        counts = Counter(sequence)
        total = max(1, sum(counts.get(letter, 0) for letter in amino_acids))
        return [counts.get(letter, 0) / total for letter in amino_acids]

    x_train = np.asarray([vector(sample) for sample in training], dtype=float)
    y_train = np.asarray([float(sample.label) for sample in training], dtype=float)
    model = Ridge(alpha=1.0)
    model.fit(x_train, y_train)
    return model.predict(np.asarray([vector(sample) for sample in held_out], dtype=float))


def length_expert(training, held_out):
    """A deliberately weak third expert, to see whether fusion can discard it."""
    return np.asarray([float(len(sample.sequence or "")) for sample in held_out], dtype=float)


def positive_control() -> bool:
    """Verify the fit recovers weights that are known by construction.

    A gate that only ever refuses is not evidence of anything. This builds a target that
    is exactly ``0.3 * expert_a + 0.7 * expert_b`` from signal-carrying experts, and
    checks that the out-of-fold fit recovers non-zero weight on those two and near-zero
    on the third. If this fails, the refusals above mean nothing.
    """
    from psbinder.registry import DatasetSample

    def make(index: int, value: float, group: int) -> DatasetSample:
        return DatasetSample(
            sample_id=f"ctl{index:03d}", tier="EXPERIMENTAL_DIRECT",
            endpoint="adsorption_amount", entity_type="protein",
            sequence="ACDEFGHIKLMNPQRSTVWY" * (1 + index % 5),
            label=value, target_type="regression", polymer="PS",
            functional_group="none", surface_form="film", source="control",
            group_keys={"study": f"g{group}", "protein": f"P{group}", "family": f"P{group}"},
        )

    import random

    rng = random.Random(20240917)
    samples = []
    for index in range(60):
        group = index % 10
        a = rng.random()
        b = rng.random()
        # Stored on the sample so the expert functions can read them back.
        sample = make(index, 0.3 * a + 0.7 * b, group)
        sample.notes = [f"{a:.6f}", f"{b:.6f}"]
        samples.append(sample)

    def expert_a(training, held_out):
        return np.asarray([float(sample.notes[0]) for sample in held_out])

    def expert_b(training, held_out):
        return np.asarray([float(sample.notes[1]) for sample in held_out])

    def expert_noise(training, held_out):
        generator = np.random.default_rng(7)
        return generator.random(len(held_out))

    experts = [
        ExpertSpec("true_a", expert_a, description="weight 0.3 by construction"),
        ExpertSpec("true_b", expert_b, description="weight 0.7 by construction"),
        ExpertSpec("pure_noise", expert_noise, description="no relation to the target"),
    ]
    result = fuse_experts(samples, experts, protocol="positive control", strategy="family")
    print("=== positive control: target = 0.3*a + 0.7*b ===")
    print(f"  fused={result.fused}")
    if not result.fused:
        print(f"  FAILED: {result.reason}")
        return False
    beta = {key: round(value, 4) for key, value in result.beta.items()}
    print(f"  beta={beta} intercept={result.intercept:.4f}")
    print(f"  oof rank agreement: "
          f"{ {k: round(v, 3) for k, v in result.oof_agreement.items()} }")
    recovered = result.beta["true_b"] > result.beta["true_a"] > 0.0
    noise_small = result.beta["pure_noise"] < 0.05
    print(f"  b weighted above a: {recovered} | noise near zero: {noise_small}")
    ok = recovered and noise_small
    print(f"  {'PASS' if ok else 'FAIL'}")
    print()
    return ok


def in_fold_comparison(samples, experts, targets) -> None:
    """Separate 'no signal' from 'signal that does not generalise'."""
    from psbinder.expertfusion import _nnls_fit, out_of_fold_matrix

    matrix, values, _ = out_of_fold_matrix(samples, experts, strategy="family",
                                           targets=targets)
    in_fold = {}
    for index, expert in enumerate(experts):
        predictions = np.asarray(
            expert.predict(samples, samples), dtype=float
        ).ravel()
        in_fold[expert.name] = predictions
    print("=== in-fold vs out-of-fold rank agreement (unseen protein) ===")
    for name in [expert.name for expert in experts]:
        predictions = in_fold[name]
        oof_column = matrix[:, [expert.name for expert in experts].index(name)]
        print(f"  {name:<20} in-fold {_agree(predictions, values):+.3f}   "
              f"out-of-fold {_agree(oof_column, values):+.3f}")
    print()
    print("  A large in-fold figure with a near-zero out-of-fold figure is overfitting.")
    print("  Both near zero means the target has little reproducible structure here.")
    print()


def _agree(prediction, values) -> float:
    from psbinder.expertfusion import _agreement

    value = _agreement(np.asarray(prediction, dtype=float), np.asarray(values, dtype=float))
    return 0.0 if not np.isfinite(value) else value


def main() -> int:
    control_ok = positive_control()

    registry, _ = build_registry(pepbd_limit_per_polymer=None)
    bad = [sample for sample in registry.samples if sample.dataset == "bad2"]
    percentiles = build_series_percentiles(bad)

    usable = [sample for sample in bad
              if percentiles.get(sample.sample_id) is not None and sample.sequence]
    # The fusion target is the within-series percentile, passed beside the samples. The
    # samples themselves are not touched: their `label` stays the number the source
    # measured, in mg/m2.
    targets = {sample.sample_id: percentiles[sample.sample_id] for sample in usable}

    print(f"BAD records: {len(bad)}")
    print(f"records with a within-series percentile and a sequence: {len(usable)}")
    print(f"distinct proteins: {len({s.group_keys.get('accession') for s in usable})}")
    print(f"distinct studies: {len({s.group_keys.get('study') for s in usable})}")
    print()

    # A single protein dominates the table. Quantify that before anything else.
    by_accession = Counter(sample.group_keys.get("accession") for sample in usable)
    print("records per protein (top 6):", by_accession.most_common(6))
    print()

    experts = [
        ExpertSpec("mechanistic", mechanistic_expert, description="aromatic content"),
        ExpertSpec("composition_ridge", composition_expert, description="ridge on composition"),
        ExpertSpec("length", length_expert, description="sequence length, a weak control"),
    ]

    in_fold_comparison(usable, experts, targets)

    for protocol, strategy in (("unseen protein", "family"), ("unseen study", "study")):
        print(f"=== protocol: {protocol} (grouping = {strategy}) ===")
        report = feasibility(usable, n_experts=len(experts), protocol=protocol, strategy=strategy)
        payload = report.as_dict()
        print(f"  samples={payload['n_samples']} units={payload['n_units']} "
              f"usable_units={payload['usable_units']} "
              f"largest_unit_share={payload['largest_unit_share']}")
        print(f"  can_fuse={payload['can_fuse']}")
        for reason in payload["reasons"]:
            print(f"    - {reason}")

        result = fuse_experts(usable, experts, protocol=protocol, strategy=strategy,
                              targets=targets)
        print(f"  fused={result.fused}")
        print(f"  reason={result.reason}")
        if result.fused:
            print(f"  beta={ {k: round(v, 4) for k, v in result.beta.items()} } "
                  f"intercept={result.intercept:.4f}")
            print(f"  oof rank agreement with the target: "
                  f"{ {k: round(v, 3) for k, v in result.oof_agreement.items()} }")
            for note in result.notes:
                print(f"    note: {note}")
        else:
            print("    the three experts are reported separately rather than averaged")
        print()
    return 0 if control_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
