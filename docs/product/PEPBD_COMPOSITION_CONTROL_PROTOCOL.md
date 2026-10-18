# PEPBD-COMPOSITION-CONTROL-01 — 2026-10-17

User explicitly authorised the next bounded exploratory experiment: distinguish
ESM representation benefit from a flexible nonlinear composition model, with
fresh holdout replication. No new architecture search, query rescue or wet test.

Fixed ESM comparator is the already-planned100k-budget endpoint's3heads, frozen.
Same100ktraining and2kvalidation records,reference target scaler,material16,
state32,readout32,dropout0.1,AdamW0.001/decay0.001,batch128,max100epochs,patience15,
validation-only equal-material Huber checkpoint choice,all3seeds averaged.

Control1 uses the exact same InteractionHead body with18raw composition inputs
instead of480ESM inputs. Fractions are normalized by100ktrain mean/std only;
C/P absent from all source12mers and explicitly outside its alphabet. No standard
deviation flooring explosion on unsupported residues. It has3,361parameters versus
ESM18,145,so control2 replaces only the input projection with18->301->32(ReLU),
giving18,136parameters and the same material-conditioning/readout body. This is
nearly total-parameter matched,not identical input depth,effective capacity or
optimization. Report both;do not choose whichever control makes ESM look better.
Existing100kraw-composition ridge provides a frozen linear comparison.

Full-source scans aggregate duplicate recorded scores by median and take lowest
10kfixed independent hashes/material without reading scores for selection. Build
Hamming<=2components globally with all previous106klocal learning records,oldpilot,
SEQ-PS inputs,literature,experimental-check and generated candidate12mers. Exclude
any component touching those references. Split remaining components by new hash
into A/B,then choose1000records/material/cohort by independent record hash.
If insufficient,stop without changing split/exclusion/sampling. Cohorts have4k
records each and no direct<=2neighbours to references or each other. This checks
new holdouts under one simulator;it is not a new independent physical study or
independent-training-split replication. Transitive paths through unsampled full-
library sequences and trajectories remain unknown.

No fresh test record enters composition fitting or checkpoint selection. Original
validation is reused because the fixed ESM heads were selected with it. Holdouts
are encoded without phenotype labels. All6composition fits and scaler freeze
before any new test metrics. No retraining ESM,lookup of old query outcomes,
selection by fresh test,or automatic retry of a started fit.

Primary comparison is per-cohort equal-material Spearman difference ESM minus each
nonlinear composition control. Secondary metrics MAE/Huber and top10/50hits into
lowest target quartile are simulation-only. Paired1000replicate bootstrap resamples
whole retained sequence components across materials;95%intervals quantify this
test-panel sampling conditional on training/simulator,not all scientific uncertainty.
Strong representation-benefit support requires positive lower bounds against both
controls in both cohorts. Otherwise report mixed/no support without rescue.
Report exact effects,PS separately,and all baseline results regardless of sign.

Meaningful tests check parameter counts,permutation invariance of composition,
and nonlinear capacity. Independent audit verifies original-source sampling and
medians,new-component exclusion,A/B balance,training membership,train-only feature
stats,checkpoint/validation replay,ridge replay,rank and tied-budget metrics,
bootstrap reproducibility,and old artifacts including user's B3 file. Keep all
frozen outputs. This is computational evidence about representation,not causal
adsorption mechanism,protein transfer or screening success. Store details in repo;
explain outcomes and what they mean in plain language to user.
