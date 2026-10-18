# PEPBD-LOCAL-SCALE-01 — 2026-10-17

User explicitly chose local execution after the 44MB clarification. Four PepBD
score workbooks are already local (43,680,488 bytes); they contain 2.3M recorded
simulation rows, not physical trajectories or adsorption observations. This new
authorisation supersedes the prior follow-up restriction to only a wet panel.
Existing experiments and their scientific verdicts remain frozen. No upload,
server purchase, deletion, deployment, or C0/literature rescoring.

Question: does increasing the amount of training data help the fixed simulation
surrogate learn a more useful ranking? This is not a whole-protein/particle utility
pass. More data and more realistic data are separate questions.

Before scoring new holdouts, freeze the attached config, source hashes, encoder,
old scaler, runner/model source and worktree snapshots. Full read-only scans verify
original source hashes and aggregate duplicate material-sequence targets by median.
Select the lowest 40,000 material+sequence hashes for each material, irrespective
of scores. Keep all source-score medians for selected sequences; no sorted-prefix
sampling or duplicated-score weighting. No trajectories are available.

Construct Hamming<=2 connected components globally across the sampled sequences
and previously exposed12mers from all old PepBD pilot records, SEQ-PS inputs,
literature and new PS experimental manifests. Exclude any component containing an
exposed sequence. This guarantees no retained direct Hamming<=2 train/val/test
neighbours, including across materials. It does not guarantee remote homology or
trajectory isolation, or components through unsampled intermediate sequences.
Component identity is its lexicographically smallest sequence. Fixed SHA256
component split70/15/15. Select500validation and1000test records per material by
independent fixed hash. These holdouts are common to every rung.

Nested balanced training sizes1000,10000,100000 total records (250/2500/25000 per
material). If grouping/exclusion leaves insufficient records for a rung, skip it
without changing sampling/thresholds. Do not inspect outcome-dependent training
choices. Freeze runnable rungs before encoding/fitting.

Frozen pretrained ESM35M encodes full12mers, removes special tokens, averages all
residue embeddings. Only mean vectors are cached, not the full token tensor.
Original capacity16 feature/target normalization is a fixed external reference
from old train, common to all sizes; never refit it with new val/test or replace
an old checkpoint's scaler. The former small train component is excluded from
the new pool, and no new holdout observation fits this reference transform.

Fit the same18,145parameter mean absolute head from scratch for each size and
seeds0/1/2. AdamW/lr0.001/decay0.001/Huber1/batch128/max100epochs/patience15; only
equal-material validation Huber selects the checkpoint. No fine-tuning backbone,
new architecture, delta task, global transformer, seed selection or hyperparameter
search. Input is the same raw residue embedding mean under a fixed affine
normalization. CPU four threads for encoding, one for head fitting.

At each rung fit per-material raw20fraction ridge alpha1 with unpenalized intercept
using that training subset only; absent C/P coefficients zero. Material-only
training-target mean is another baseline. No phenotype labels are used.

Only after all predefined fits/baselines complete, unseal new test targets and
compare all rungs together. Primary descriptive learning curve is equal-material
Spearman, secondary standardized MAE/Huber and hits in the lowest experimental-
proxy target quartile at budgets10/50 per material. That quartile is a predeclared
simulation evaluation definition, not an adsorption hit threshold. Uniform random
expectation and tied-selection fractional credit are reported. All rungs and
seeds retained; no best-test-size selection or statistical generalization claim.
These samples share one simulator/source and trajectory IDs are unknown.

Independent verification: recompute sampler selection/source hashes, certify
cross-split Hamming<=2 isolation, exclusion/nesting/size balance, test-target
masking during fitting, singleton encoder replay, every checkpoint prediction and
metrics, per-material ridge normal-equation replay, frozen old68PepBD artifacts
and329historical hashes including original B3 status. Restore nothing and delete
nothing. Completed components/feature chunks are resumable only when hashes and
exact config match; incomplete training is an explicit event, not silent retry.

No conditional server request: measure local encoding throughput, memory and
completed run time. Report any resource failure honestly; do not install CUDA or
start remote jobs. This is a new project phase; session handover is recommended
under Session Hygiene Protocol. Current user instruction authorises local work;
keep repo state sufficient for a successor without requiring a new chat to proceed.
