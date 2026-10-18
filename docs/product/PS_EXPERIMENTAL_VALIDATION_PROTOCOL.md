# PS-EXPERIMENTAL-01 — frozen before predictions, 2026-10-16

Objective: assess whether the fixed PepBD simulation surrogate can help prioritize
real PS adsorption tests. This is retrospective external checking, not a blind
trial. Literature outcomes have been read; model predictions for the new queries
have not. No network training, model/seed selection, threshold fitting, or retries.

Candidate: existing ESM-2 35M mean absolute model, material dimension 16, equal mean
of seeds 0/1/2, PS only, smaller standardized simulation proxy is more favorable.
Use full residue sequences and original scaler; omit no residues or favorable
windows. Keep FAM labels, fusion scaffolds, disulfides and missing conditions explicit.
No cross-material score comparison, calibrated probability, or C0 rescoring.

Primary panel: MAPS-D paper (10.1039/d5ra02983j), Figure 3B sequences and Figure 6
cell-free retention, using the 15-minute wash endpoint and qualitative author
descriptions rather than estimated exact bars. New 15mers S3 and S5 are higher
retention than S10. All were C-terminal FAM-labelled, 0.5 mg/mL in ddH2O, 50 uL
spots, 10-minute contact at room temperature on ethanol-cleaned PS coupons;
DI-water washes at 40 rpm. This is residual fluorescence after washing, not KD,
initial adsorption, particle removal, or unmodified 1 um particle binding. Unequal
molar concentrations and fluorophore effects remain limitations. Sequence source
is a figure; no supplier certificate or raw sequence file is available.

S3/S5/S10 are primary because they were not in the old literature panel and no
special free-peptide assay artifact was reported for them. LS2/LS6 already had
predictions in the old panel: secondary five-peptide panel adds both, with clear
prior-exposure labels. S7 has unusually bright fluorophore and an author-discussed
on/off-cell discrepancy: excluded from primary, included in a six-peptide sensitivity
analysis with its published weak free-peptide retention, not labelled nonbinding.
Do not pool on-cell and free-peptide endpoints. The Figure 3 table/on-cell graph
and narrative show apparent S7 discrepancies; no on-cell numeric ranking is used.

Primary metrics: both stronger-vs-S10 directions (half credit for a score tie within
1e-6); hits, precision and strong-peptide recall at budgets k=1 and k=2. A hit here
means selecting a published higher-retention member of this panel, not passing an
adsorption threshold. Handle model ties by averaging over all permutations within
1e-6 score blocks. Report per-seed directions without choosing seeds. Secondary
panels use the same budgets plus k=3; no new pass criterion based on their results.
Uniform random selection is computed exactly over all subsets at each budget,
with expected hits, distribution, expected precision and recall. All-panel ties
are a material-only baseline. Do not turn correlated pair checks into independent
samples or calculate a confidence interval from three seeds.

Simple baselines (fixed here, no tuning):

1. Raw 20-residue composition ridge, alpha=1, unpenalized intercept, fitted once
   using only the PS records in the old pilot train split, standardized target using
   PS training mean/std from capacity run. No validation/test labels or experimental
   outcomes fit any coefficient. No feature std division. C/P coefficients are
   forced zero because neither residue occurred in training; their effects remain
   unknown. Raw frequencies remain bounded for external sequences. This corrects
   the previous invalid extrapolation comparison without changing an old artifact.
2. Aromatic fraction (F/W/Y), higher preferred. Parameter-free but chosen after
   reading literature and therefore a literature-informed heuristic, not an
   independent mechanistic test. Ties get fractional credit.
3. Material-only tie / exact random selection. No material distinction within PS.

Supplementary diagnostic: reference mature LCI/TA2 cores vs newly reported Y->E
weak variants in 10.1002/advs.77104. LCI-Y29E-Y30E has reduced QCM-D retained mass;
TA2-Y16E-Y38E has reduced eGFP-fusion fluorescence. Reference sequences plus named
mutations are computable, but exact experimental full constructs remain unresolved.
TA2 is explicitly an eGFP fusion; do not call its core an exact construct. These
two directions have one study, previously exposed WT cores, no independent utility
gate. MacHis variants are excluded from scoring without a verified sequence.

Evidence gate: customer utility can pass only with construct/endpoint/condition
matched particle experiments, enough independent studies/families, and a meaningful
advantage over valid simple/random controls. This single tiny PS-film dataset cannot
pass that gate even if all predictions agree. Report a descriptive signal or a
failure, and evidence_insufficient for real-particle test savings. Wet-panel advice
is a proposal, not performed work. No server, deployment, upload or deletion.

Freeze manifest, protocol/script/model/scaler/source hashes and preflight before
fitting baseline or external inference. Retain old artifacts and all worktree
changes, particularly B3 drive_status.json. Independently replay predictions,
training-only baseline coefficients and exact tie/random metrics; check historical
snapshot and pre-existing artifacts after work. No result-driven alteration.
