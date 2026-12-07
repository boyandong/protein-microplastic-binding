# AMP Multi-Objective Physics-Informed MVP

Isolated experimental MVP testing whether **first-principles physicochemical + chemical-graph representations** and **uncertainty-gated Pareto selection** outperform the frozen `ESM-2 35M + FiLM (InteractionHead)` baseline on real antimicrobial peptide (AMP) potency (`MIC`) and hemolytic toxicity (`HC50`) under strict sequence-homology isolation.

> **Workspace isolation note:** Kept completely separate under `amp_mvp/` so no frozen file, checkpoint, or evidence record of the parent `AI moringa` repository is modified.

## Benchmark & Data

- Source: `anthol42/qmap_benchmark_2025` (`dbaasp.json` + homology-isolated `benchmark_split_0..4.json`), derived from DBAASP.
- Targets (`log10` consensus values in $\mu\text{M}$):
  - `Escherichia coli` MIC
  - `Staphylococcus aureus` MIC
  - `Pseudomonas aeruginosa` MIC
  - `hc50` (mammalian erythrocyte hemolytic concentration)
- Evaluation subsets:
  1. **Full Realistic AMP Pool** (retaining C-terminal amidation `AMD`, N-terminal acetylation `ACT`, D-amino acids, `O`/`B`, and intrachain disulfide/amide bonds).
  2. **Canonical Unmodified Linear Subset** (ablation removing terminal/bond/non-canonical differences so pure sequence models are tested fairly).
  3. **Paired `(MIC, HC50)` Subpool** for direct multi-objective Top-K active+safe retrieval evaluation.

## Model Arms (Identical Homology-Isolated Splits)

- **Arm 0 — Floor Baselines**:
  - `ConditionMedian`: per-condition training median.
  - `CompositionRidge`: 20-AA composition + length + condition interactions.
- **Arm 1 — Repo FiLM Baseline (`ESM2-FiLM`)**:
  - Frozen `facebook/esm2_t12_35M_UR50D` (local cached snapshot) mean residue embeddings (480-d) + `InteractionHead` (`state_dim=32`, `condition_dim=16`, FiLM $\gamma/\beta$ modulation, 3-seed ensemble).
  - Plus `ESM2-PerTask-MLP/Ridge` to separate ESM representation limits from multi-condition FiLM pooling.
- **Arm 2 — First-Principles Physics + Chemical Graph (`PhysChem-XGB` / `PhysChem-FiLM`)**:
  - Explicit biophysical descriptors (pH-aware net charge at pH 5.5/7.4/9.0 including terminal caps & Orn/DAB, charge density, $\text{p}I$, Wimley–White interfacial/octanol partitioning $\Delta G$, Eisenberg/KD hydrophobicity & helical/sheet hydrophobic moments $\mu H$, local hydrophobic/cationic patch peaks, Arg/(Arg+Lys), Boman/aliphatic indices, N-to-C asymmetry, modification flags) + RDKit SMILES descriptors & Morgan fingerprints (when SMILES available, with explicit missingness mask).
- **Arm 3 — Hybrid (`Hybrid-PhysChem-ESM`) + Uncertainty-Gated Pareto Funnel**:
  - Combines Physics/SMILES descriptors + regularized ESM-2 35M features, paired with ensemble std + feature-space OOD gating and a conservative safety lower bound before Pareto ranking.
