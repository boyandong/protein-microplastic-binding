"""Print the Stage 0 pipeline statistics from outputs/stage0/oof_predictions.json.

Stage 0's job is to show that the apparatus is trustworthy, not to report a
performance claim. These figures are therefore quoted in docs/STAGE0_VERIFICATION.md
as apparatus evidence: they demonstrate that the pipeline produces numbers, that the
trivial control is correctly undefined, that the per-fold and pooled values agree, and
that the treatment is not obviously broken. They are **not** a Stage 1 result, and
nothing here is a validated effect.

    python tools/stage0_stats.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE1_SCOPE = {"delta_plus_amine", "delta_minus_carboxyl"}


def main() -> int:
    path = ROOT / "outputs" / "stage0" / "oof_predictions.json"
    if not path.is_file():
        print(f"missing {path}; run tools/stage0_verify.py --gates B first")
        return 1
    payload = json.loads(path.read_text(encoding="utf-8"))

    print("Stage 0 apparatus figures — NOT a Stage 1 result")
    print("=" * 74)
    for name, run in payload["runs"].items():
        scope = "IN Stage 1 scope" if name in STAGE1_SCOPE else "OUT of Stage 1 scope"
        treatment = run["metrics"]["treatment_esm_ridge"]
        control = run["metrics"]["control_train_mean"]
        per_fold = treatment["rho_per_fold"]
        joined = ", ".join("undefined" if v is None else f"{v:+.3f}" for v in per_fold)
        print(f"{name}   [{scope}]")
        print(f"    n = {run['n_proteins']}    target sd = {run['target_sd']:.3f}")
        print(f"    treatment (frozen ESM-2 480d + ridge, alpha="
              f"{payload['config']['ridge_alpha']})")
        print(f"        rho, fold-standardized = {treatment['rho_fold_standardized']}")
        print(f"        rho, per fold          = [{joined}]")
        print(f"        rho, per-fold mean     = {treatment['rho_per_fold_mean']}")
        print(f"        rho, per-fold sd       = {treatment['rho_per_fold_sd']}")
        print(f"        MAE                    = {treatment['mae']:.4f}")
        print(f"        constant-baseline MAE  = {treatment['constant_target_mae']:.4f}")
        print(f"    control (per-fold training mean)")
        print(f"        rho, fold-standardized = {control['rho_fold_standardized']} "
              f"(undefined: no within-fold ranking)")
        print(f"        rho, naive concatenation = {control['rho_pooled']}")
        print(f"    naive-concatenation minus fold-standardized (treatment) = "
              f"{run['comparison']['pooled_vs_fold_standardized_gap']}")
        print(f"    treatment minus control: not defined — the control's fold-standardized "
              f"value is undefined, so the endpoint is judged against the permutation "
              f"null, not against that subtraction")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
