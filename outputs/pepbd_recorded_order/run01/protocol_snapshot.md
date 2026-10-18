# Fixed follow-up chain — 2026-10-17

The user explicitly authorised subsequent experiments without repeated approval.
Two bounded inference-only experiments are frozen before any new predictions.
The completed composition-control evidence and all previous queries stay intact.

1. PEPBD-RECORDED-ORDER-01 tests target-bearing PS12mer pairs with exactly equal
amino-acid composition. Full workbook duplicates aggregate by median. Components
are built across all valid deduplicated PS sequences and every prior exposed12mer,
including the new composition holdouts and generated panel. Any component touching
prior exposure is excluded. Group eligible sequences by sorted composition, retain
families with at least two variants, order families and variants by fixed hashes.
Take the first two variants, greedily retain at most512families with no component
reused by a different family. Never choose variants by measured target or prediction.
If fewer than50families survive, record insufficient evidence without relaxing rules.
Predict using the frozen100k ESM3heads and both frozen composition3head controls.
Primary: equal-weight pair-direction agreement against recorded simulation targets,
excluding exact target ties only from that direction metric. Composition ties earn
half credit. Report all ties, each seed, exact pair deltas, paired-difference MAE,
delta correlation and a preset |target delta|>=0.1standardised sensitivity subset.
Bootstrap whole selected families2000times; source trajectories remain unknown,so
the interval is not physical/independent-study uncertainty. Support requires at
least50informative pairs and the primary95%lower bound>0.5. A negative result is
retained without pair selection, refits or rescue. This tests sequence-order signal
in actual simulator records,not causal adsorption mechanisms or real experiments.

2. PEPBD-PROTEIN-DOMAIN-01 executes after recording/analyzing experiment1 regardless
of its sign, because applicability remains unresolved in either case. Freeze C0's
existing104aa input plus P00698,P02769,P61823,P00711 reference proteins before
scoring. Download official UniProt JSON; require one uniquely defined Chain with
exact boundaries; otherwise mark unavailable without substitution. Mature reference
sequences are not claimed to match any physical experimental construct. C0 is an
exposed user-reported positive with construct unconfirmed. Other proteins are
unlabelled for this comparison,never negatives. This is a predeclared convenience
pool,not a recommended-protein efficacy benchmark.

Use exactly the same frozen ESM100k heads,all3seeds. Primary view is whole-sequence
residue mean. Score all stride1isolated12mers and report their mean as an explicit
aggregation sensitivity diagnostic; also report the mean of noC/P windows with
coverage stated,without replacing primary view. No best-window selection. Compare
pool ranks across views and seeds without choosing a view by C0's result. Quantify
length/C/P/task-support mismatch; train-only feature .5%/99.5%marginal ranges and
standardised feature norms calibrated descriptively on the two previously frozen
PS holdouts,never as adsorption uncertainty probabilities. Sixteen fixed composition-
preserving full-sequence shuffles/protein test score sensitivity only; no binding
labels or null-hypothesis mechanism claim. Store whole inputs/features/all scores.
Architecture audit records that pH,particle size,salt,surface never enter this head.

All model/source/normalisation/protocol/code and prior-run hashes freeze before
preparation/scoring. Checkpoints are never retrained. Independently verify pair
sampling,source medians,composition ties,exposure/component rules,sequence provenance,
window coverage,feature/prediction replay,rank aggregation and preservation. Use
local CPU only. Do not purchase,upload,deploy,delete or generate new wet outcomes.
Stop this chain after two experiments and readable synthesis; update handover.
