# Peptide Encoder (`P v1`) Status & Upgrade Triggers

> Scope: Isolated working notes inside `amp_mvp/p_pretrain/` (separate from frozen parent `AI moringa` project files).
> Date recorded: 2026-12-03

## 1. Current Frozen `P v1` Artifacts

- **Architecture**: `PeptideWorldEncoder` (`d_model=256`, `6` edge-biased Transformer layers, `8` heads, `z_dim=256`, total pretrain params `5,546,214`). See `model_residue_graph.py`.
- **Input Representation**: Residue-block vocabulary (`28` tokens including `O`, `B`, `X`, `<MASK>`) + `5`-dim modification flags (`is_d`, `is_nme`, `nterm_act`, `cterm_amd`, `has_bond`) + `12`-dim deterministic monomer chem features + pairwise `(dist_bucket, bond_type, chiral_pair)` attention/crosslink edges. See `schema_and_chem.py`.
- **Pretraining Corpus (QMAP Split-0 leak-free)**:
  - Total parsed: `74,273` (`cycpept=8,466`, `uniprot=18,360`, `megascale=29,435`, `dbaasp=18,012`), zero `MIC`/`HC50` labels exposed.
  - Blocked (`>=0.60` identity vs QMAP Split 0): `5,852/74,273`.
  - Pretrain train/val & held-out cyclic test: `62,521` train / `5,109` val / `833` CycPepMPDB official test. See `results/corpus_manifest.json`.
- **Selected Checkpoint**: `Epoch 20` (`best_val_loss=2.4548`) stored on remote `/root/autodl-tmp/amp_p/checkpoints/p_encoder_best.pt` (also `p_encoder_last.pt` at Epoch 40). Local results saved in `results/pretrain_summary.json` and `results/downstream_eval.json`.

## 2. Verified `P v1` Strengths & Honest Weaknesses

### Verified Strengths
- **2D physical properties internalized**: `val_phys2d_r2 = 0.9884` (Ep 20), `0.9917` (Ep 40).
- **CycPepMPDB official test (n=833)**: Linear `P-World-Ridge` achieved Spearman `0.5463` / R² `0.2559` (vs RDKit `FreePhys16-Ridge` `0.3493` / `0.0799`); `P-World-XGB` reached `0.5491` / R² `0.2682` (MAE `0.5533` vs `0.6173`).
- **QMAP Split-0 Modification Pairs (zero ties failure solved)**: `z_P` distinguished `87.4%` of `628` modification pairs (cosine dist `0.0514` vs `ESM2` `4.08e-9`); directional accuracy improved from `ESM2` `0.500` to `0.632` (`P-World-FiLM` EC) / `0.708` (`Hybrid-P-World-CorePhys92-FiLM` EC) and `0.828` (`P-World-Ridge` HC50).
- **Low-data regime (`N=200` on QMAP Split 0)**: `P-World-FiLM` reached Spearman `+0.4881` (EC) and `+0.3725` (HC50), beating `ESM2-FiLM` (`+0.3844` / `+0.3425`) and `CorePhys92-XGB` (`+0.3808` / `+0.2934`).
- **Multi-objective screening (Top-20 out of 460 paired tests, base hit rate 22.6%)**: `P-World-FiLM__naive_SI` hit `11/20 (55%)`; `pareto_ood_safe` reduced severe toxicity `<50uM` to `1/20 (5%)` vs pool `33.7%`.

### Known Weaknesses (To Watch During E/A Integration)
1. **Coarse non-canonical sidechains**: `<X> + 12-d scalar chem summary` drops atom-level substituent topology on unusual non-natural monomers.
2. **Coarse 3D understanding**: `val_phys3d_r2 = 0.4392` (Ep 20, max `0.514` Ep 14), trained only on unoptimized short `<=11aa` single ETKDGv3 conformers without pairwise residue-distance supervision.
3. **Late-epoch task conflict on MegaScale proteases**: At Ep 40, `chymo_rho` degraded to `-0.3893` (from `+0.3117` at Ep 20) and `tryp_rho` to `+0.5071` (from `+0.6194`), showing capacity/family conflict inside shared 256-d latent space.
4. **Full-data ceiling vs hybrid ESM2 + fingerprints**: On full Split-0 training (`n=13,648`), `Hybrid-PhysChem-ESM-XGB` still leads on `SA` (`0.4697`), `PA` (`0.4568`), and `hc50` (`0.5154`).

## 3. Triggers: When to Come Back & Upgrade `P v1` -> `P v2`

Flag to the user immediately to revisit `P` if downstream `E/A` experiments hit **any** of these 3 symptoms:

1. **Trigger 1 — Non-canonical / Cyclic Substituent Blindness**: Errors cluster on analogs with non-natural sidechains or close aromatic isomers where `P + CorePhys` fails to improve over atom fingerprints.
   - *Fix for `P v2`*: Add a lightweight local atom-level GNN/MPNN encoding each non-standard monomer's SMILES directly into the residue token instead of relying on `<X> + 12-d`.
2. **Trigger 2 — Cross-Family Cold-Start Failure After Adding `E/A`**: On unseen peptide families paired with new `E/A` conditions, `z_P + E/A` underperforms simple `CorePhys92` even after tuning the interaction head.
   - *Fix for `P v2`*: Separate protease/folding heads or reweight noisy tasks, expand unsupervised peptide sequences, and prevent multi-task interference.
3. **Trigger 3 — Long-Range 3D Contact / Binding-Patch Bottleneck**: `E/A` errors show the task depends on long-range 3D folding/amphipathic face alignment that local motif features miss.
   - *Fix for `P v2`*: Supervise pairwise residue distance maps / 3D structure-model embeddings instead of only 3 global ETKDG scalar targets.

## 4. Recommended Next Step

- Proceed directly to `E/A` data discovery and end-to-end `P + E + A` prototyping (keep `z_P` frozen paired with free RDKit/CorePhys features as the default `P` feature bank).
- Remote GPU (`/root/autodl-tmp/amp_p/`) artifacts can safely sit on disk with GPU compute powered off until needed.
