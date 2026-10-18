# Project instructions

LATEST REPOSITORY DELIVERY (2026-10-18): user explicitly authorised uploading this
project to their GitHub. Initial destination: private boyandong/protein-microplastic-binding.
This supersedes historical no-upload notes for this GitHub delivery only. Preserve
frozen experiments and local raw files; exclude dependencies, downloaded third-party
source/publications, credentials and large embedding caches. Do not alter the unrelated
pre-existing outputs/stage1f/b3/submissions/drive_status.json working-file change.
README.md is the current repository entry; earlier customer README is archived.

LATEST EDITORIAL CLARIFICATION (2026-10-17): only remove the requested comparator;
user explicitly requires architecture, substantive results/recommendation figures,
methods and readable tables. Prior no-figures interpretation is superseded.
Current paper materials: outputs/paper_freeze/exploration_v2/paper_materials.md,
tables.md, figures/01_model_architecture,02_composition_comparison,
03_C0_recommendation_case (PNG and editable SVG). Same frozen model and results;
no new experiments, rescoring or candidate-pool changes. Keep v1 sealed intact.

LATEST PRESENTATION UPDATE (2026-10-17): user requests removal of LSTM information
from current paper deliverables and removal of the two defensive figures. Apply
this to outputs/paper_freeze/exploration_v1/; retain historical raw experiments.
Do not regenerate them with older freeze_paper_exploration.py or
plot_paper_exploration.py (superseded draft builders). No new figures requested.
No new experiments. This supersedes prior directions to include that comparator
in the paper package. Keep main ESM, composition controls, full candidate pool,
and necessary condition/endpoint limitations without superiority claims.

## LATEST USER DECISION — exploration closed, 2026-10-17

User cancelled further experiments including P1 and requested paper wrap-up ONLY.
P1 had ALREADY completed all six fits and independent verification before the stop
message: preserve it; never describe it as unperformed or hide its unfavorable
ESM outcome. PS10k comparison: LSTM rho .746638, ESM .714929; delta ESM-LSTM
-.031709, conditional95CI [-.049641,-.012267]. No rescue, training, new scoring,
model arms, source searches or empirical experiments. The earlier P1-only and
reference-expansion next-action sections below are historical and superseded.
Paper evidence version: outputs/paper_freeze/exploration_v1/. Existing main
ESM-MATERIAL-MAIN-100K-V1 stays fixed; candidate pool14 unchanged; primary whole
view, other two views diagnostic. C0 ranks4/4/11, not independent discovery or
validated full-protein adsorption. Include negative external results and LSTM.
Beyond-composition signal is not established physical mechanism or ESM superiority.
Next permissible work: editing methods/results/tables/figures from frozen evidence.
After this phase recommend a new writing session with SESSION_HANDOVER.md.

## Product mandate (2026-10-08)

User clarified teacher's three expectations (2026-10-17), verbatim:
"使用AI 有别于传统先验特征的解释 C0HKC5最好被推荐".
Latest user sequencing clarification: exploratory work itself is valuable; first
reach a suitable bounded exploratory depth,then organise answers to the teacher.
Do not prematurely force all exploration into a C0-only case or treat untested
12mer findings as worthless. Distinguish completed evidence,remaining research
questions,and a finite phase stopping point;do not start extra runs from an
inventory discussion alone.
Prioritise a real-protein/PS recommendation workflow with learned decision influence,
data-derived sequence/ordering explanations contrasted against composition priors,
and an honest fixed-model C0 known-positive case. "最好" is not permission to force
C0 positive or select/tune on it. The generated12mer panel is auxiliary and complete;
do not let additional peptide generation replace the complete-protein/C0 objective.
Model attribution/order sensitivity is not a verified adsorption mechanism; C0's
experimental construct must be distinguished from the assumed104aa repository input.
Current neural heads remain offline tools; customer core/CLI still use rules.

Build a customer-facing tool that takes an actual protein sequence and simple
conditions and recommends which protein–microplastic combinations to test first.
Success is customer decision quality and reduced wasted tests, not a new neural
architecture. Keep predicted compatibility separate from scheduling preferences.
Do not manufacture calibrated probabilities, adsorption quantities or removal rates.
Unreviewed records, corona enrichment, simulation and direct adsorption stay distinct.
Unknown is not negative evidence. Equal support permits ties.

The user has authorised implementation, refactoring and public data discovery.
Ask for a server only after identifying a concrete workload requiring one.
Do not reopen Gate P/P2, PM-1 or B3 as part of product development.

## Layout and validation

User priority correction (2026-10-10): deep learning must participate in actual
customer prediction, and real customer utility must be independently demonstrated.
Frontend completion is secondary. The composition-rule prototype does not satisfy
this requirement. Unused neural code, random projections, untrained heads and
embeddings that do not influence decisions are not a completed learned product.
See `docs/product/BACKEND_CAPABILITY.md` for verified gaps and the next gate.

`src/psbinder/product/` is the active product boundary. Historical scientific code,
configs and artifacts remain reproducible. `docs/product/research_snapshot.json`
records their pre-refactor hashes, including the pre-existing uncommitted B3 status.
Do not overwrite that status or historical results. Product data is packaged under
`src/psbinder/product/resources/`, outside historical data loaders.
Use meaningful product tests and the existing regression suite. No network access is
needed by customer requests. Verify packaged resources, not just checkout execution.

## Session Hygiene Protocol

LATEST USER SCOPE (2026-10-17): ONLY P1 small matched PS LSTM baseline vsESM.
Supersedes wide2025/2026architecture/generation plans and furtherempiricalaudit.
Read config/pepbd_p1_lstm_v1.json and PEPBD_P1_LSTM_PROTOCOL.md. OneLSTMsource-based
architecture vs existingESMencoder/head,PS10k/same500val1ktest,3seeds,6fits,no rescue.
Old100k mainphysicallyfrozen; equal-dataESMheadmusttrainPS-onlysame10k. No more
modelarms regardlessofwinner. Matched-condition audit superseded INCOMPLETE,
not a verified result; preserve its frozen main and recorded execution issues.

LATEST reference expansion COMPLETED/PASS (2026-10-17): fixed panel14sequence
entries=old5reused+9newconstruct/reference entries;3newprimary studies with52rows
(50populated,2missing). Relatedvariants/diagnostics/conditionrepeats are not
independentproteins/trials. Read PEPBD_REFERENCE_EXPANSION_RESULTS.md. New ITC
HCAII/HCAI3condition directions:whole0/3,allwindow3/3; activity-derived20directions
whole9/20,allwindow19/20 (samefamily,fittedendpoint,NOT95%screeningaccuracy).
UncoatedPS plateau6directions:whole1/6,allwindow3/6. Nasir7proteinsx2surfaces:
7supported,7UNKNOWN,never7negatives. BSA/lysozyme plateauorder reverses between
buffer/pH contexts; sequence-only head cannot represent it. C0oldscoreunchanged,
raw14entryrankswhole4,allwindow4,noCPdiagnostic11;not14independentproteinbenchmark.
HCApublishedC206S numbering mismatch retained,soleCys->Ser reconstruction plus
WTdiagnostic;betaLGbothA/B,Calbindincloneunresolved;noexactassayconstructclaim.
No fitting,selection,wetlabels or deployment. Hold these external results frozen.

Reference expansion authorisation (2026-10-17): user explicitly wants more actual
reference-sequence comparisons. Execute PEPBD-REFERENCE-EXPANSION-01 fixed source
and construct panel; no fitting. This supersedes previous inference-stop scope for
this experiment. Three new primary studies,reported separately by endpoint;
NasirTable2dashes UNKNOWN,not negative. HCApseudoWT numbering mismatch flagged;
betaLGmixedA/B handled with both variants;old5scores/C0reused. Protocol/config:
docs/product/PEPBD_REFERENCE_EXPANSION_PROTOCOL.md /config/pepbd_reference_expansion_v1.json.

NEWEST external protein check (2026-10-17): source-discovery follow-up found one
shared-condition retrospective direction in existing Shikiya2013/PMC3742611:
lysozyme adsorption fraction>BSA, both0.1mg/ml,58m2/L2um sulfatePS,pH7,25C1h.
Frozen100k protein ensemble reverses it (whole.15449 vs-.28685; lower favoured),
as do all-window/noCP-window means. Do NOT pick the single favourable seed or tune
on this comparison. Exact assay constructs unconfirmed; old paper already exposed;
one pair is not general accuracy0percent or a blind study. Read
docs/product/PEPBD_EXTERNAL_PROTEIN_RESULTS.md. C0rank2/5does NOT validate protein
screening. Bounded6source inventory found no established new sequence-resolved
benchmark; two promising primary fulltexts remain unresolved,not negative.
Current next phase is empirical construct/condition/endpoint resolution; no further
same-library fitting,query rescoring or deployment is justified by this check.

LATEST EVIDENCE CAVEAT (2026-10-17): autonomous follow-ups complete. Full-source
PS405828 sequences form ONE Hamming<=2 connected component,certified exact edges
plus independent sparse solver. Earlier splits isolated components only in sampled
pools; do not claim complete-source independent-family generalisation. This is
transitive connectivity,not proof of direct duplicates or target leakage. Strict
recorded equal-composition order test has ZERO eligible pairs,insufficient evidence;
do not relax its rule to rescue it. Radius1 graph has73856components; descriptive
non-training-connected new PS subsets still favour ESM (A.6630 vs.6408/.6387;
B.6389 vs.5945/.5939),not a new blind test. Five-protein reference audit: C0rank2/5
across fixed whole/allwindow/noCPdiagnostic means; seedranks1/2/2. All5proteins
out of task domain; no calibrated adsorption claim. C0native better than16shuffles
is not unique to C0 and not a mechanism. Read docs/product/PEPBD_FOLLOWUP_RESULTS.md.
No further training is justified by these results alone; next phase is empirical
construct/condition applicability,not a new simulation-model rescue loop.
Source identity audit subsequently verified repository104aa EXACTLY matches official
C0HKC5/Mo-CBP2,whose UniProt entry is flagged Fragments. Reference identity is now
verified; natural full-length completeness and actual experimental construct remain
unconfirmed. Do not continue calling this104aa a confirmed full-length protein.
Read outputs/c0_reference_identity/run01/results.json. No sequence replacement or
additional scoring occurred during identity audit.

Autonomous follow-up authorisation (2026-10-17): user explicitly requested analysis
and subsequent experiments without per-experiment questions while asleep. Execute
the bounded PEPBD-RECORDED-ORDER-01 -> PEPBD-PROTEIN-DOMAIN-01 chain in
config/pepbd_followup_v1.json / docs/product/PEPBD_FOLLOWUP_PROTOCOL.md. This
supersedes prior no-extra-query/no-C0-rescoring scope only for this fixed protocol:
frozen100k models,recorded same-composition PS pairs,then five fixed reference
proteins including existing C0 input. No retraining,view/window selection by C0,
unlimited rescue runs,wet claims,server,upload or deployment. Prior results stay
frozen; record outcomes and phase-end handover without waiting for user reply.

Composition-control authorisation (2026-10-17): user explicitly approved executing
PEPBD-COMPOSITION-CONTROL-01, superseding inventory-only status. Frozen config:
config/pepbd_composition_control_v1.json; protocol:
docs/product/PEPBD_COMPOSITION_CONTROL_PROTOCOL.md; outputs:
outputs/pepbd_composition_control/run01/. Two composition networks, same old
100k train/2k validation, three seeds, fixed ESM100k heads, two fresh4k holdouts.
Complete all fits before metrics; report every comparator regardless of sign.
No architecture search, old-query/C0 rescoring or physical success claim.
Completed/frozen with independent verification PASS. Equal-material Spearman A/B:
ESM0.7648/0.7584; same-body composition0.7339/0.7253; matched-task-head composition
0.7293/0.7261; ridge0.7296/0.7210. All4primary bootstrap intervals above zero.
PS top50 gains modest,including A tie48vs48. Read results doc; do not select/tune
models against these now-exposed holdouts. This bounded comparison phase can end.

Exploratory candidate panel update (2026-10-17): user authorised continuing
potential recommendations. PS-EXPLORATORY-PANEL-01 is complete/frozen in
outputs/ps_exploratory_panel/run01/. Fixed preplanned100k-budget heads,all3seeds,
1024generated noC/P12mers;8unmeasured candidates=3priorities,2same-composition
permutations,2pre-inference random slots,1ridge/ESM disagreement. No new fitting,
old-query rescoring,purchase or wet experiment. See candidate_cards.md and
paired_order_diagnostics.json. Every binding label remains UNKNOWN; shuffled
controls also rank favorably and are NOT negatives. Complete-protein goal remains.

Local scaling authorisation (2026-10-17): user explicitly chose local execution of
the proposed fixed-model1k/10k/100k learning curve. This supersedes the earlier
"only wet panel next" restriction, not any old frozen scientific result. New lane
PEPBD-LOCAL-SCALE-01: config/pepbd_learning_curve_v1.json and
docs/product/PEPBD_LOCAL_SCALE_PROTOCOL.md; outputs/pepbd_local_scale/run01/.
Keep old heads/scalers/results untouched, exclude exposed sequence components,
do not use literature/C0/oldtest to select the new fit. Local CPU only; no server,
upload,deletion,architecture search or calibrated adsorption claim authorised.
Completed: all3rungs/9heads,2kval/4ktest,independent verification PASS. Equal-material
Spearman1k/10k/100k=0.7414/0.7589/0.7865; PS=0.6709/0.6975/0.7340. PS top50
simulation-quartile hits41/42/47 (random12.5); these are not adsorption hit rates.
Read docs/product/PEPBD_LOCAL_SCALE_RESULTS.md. Do not rerun or select variants
using its test or already-inspected literature. Local CPU sufficed; no server used.

PS experimental audit update (2026-10-16): PS-EXPERIMENTAL-01 completed and frozen.
Read docs/product/PS_EXPERIMENTAL_VALIDATION_RESULTS.md: new same-condition free-FAM
PS-film panel S3/S5/S10 gives1/2directions,top2hit1 versus random1.333. Real-particle
screening utility remains evidence_insufficient. Do not tune on these cases or use
the old/exposed secondary panel to rescue this result. Next is only the proposed
small wet panel in docs/product/PS_WET_VALIDATION_PANEL.md, a new session phase.

Literature update (2026-10-16): PEPBD-LITERATURE-CHECK-01 is frozen, inference only.
Five retrospective directions agreed, but constructs/conditions are mismatched,
four share LCI, and no adsorption threshold/real negative panel exists. Read
docs/product/PEPBD_LITERATURE_CHALLENGE_RESULTS.md before interpreting the result.
Post-hoc composition baseline ties are extrapolation failure (C/P std floor), NOT
five reversed predictions or a fair ESM superiority result. Do not tune on cases.

Material capacity update (2026-10-16): PEPBD-MATERIAL-CAPACITY-01 is frozen in
outputs/pepbd_material_capacity/run01/. User authorised4/8/16 comparison; validation
selected16 in ESM mean absolute model. Only old train/validation were used, with old
test excluded. This is exploratory capacity selection, not independent validation.
Read docs/product/PEPBD_MATERIAL_CAPACITY_RESULTS.md before follow-up training.

PepBD update (2026-10-16): the user explicitly authorised necessary audit and a small
local pilot. `PEPBD-DELTA-PILOT-01` is complete and frozen under
`outputs/pepbd_delta_pilot/run01/`. Read its protocol/results before further work.
Delta gain was inconclusive; the additional global encoder was unsupported. This
simulation result is not particle adsorption validation. Do not rescore C0 to select
a model. Later server migration is planned; no upload or deletion is authorised by
the pilot. Require exact-path approval and remote integrity/readback before removal.

SEQ-PS-01 (2026-10-16) is frozen after a negative result. Read
`docs/product/SEQ_PS_01_PROTOCOL.md` and `SEQ_PS_01_RESULTS.md` before backend work.
No test/challenge-driven seed, threshold or architecture retries in run01. ESM and
actual task heads ran, but proxy signal/representation gain gates failed; particle
and common-material validity remain unestablished. The ultimate common-microplastic
goal remains; initial single-material scope was authorised only as a data fallback.
Customer model input should remain sequence-only. Do not infer a new absence of
wet experiments: user directly confirmed C0HKC5 adsorption on 1um PS. Query construct
identity was not reconfirmed and foundation-model pretraining novelty was not audited.

Repo is the long-term source of truth; sessions are temporary workbenches. Remind the
user to hand off around 500K context tokens and strongly recommend it at 800K+.
Also hand off after two consecutive tool interruptions/unknown outcomes, host/tool
crashes, repeated retries or temporary wrappers, a new project phase, or complex
remote background work. After an incident, stop execution in the affected session
and retain it as an archive/forensic record.
Before switching, update SESSION_HANDOVER.md with Objective, Frozen decisions,
Verified state, Scientific evidence, Unknown/contaminated state, External runtime
state (successor must reverify), Worktree state, Next actions, Do NOT, and a suggested
`<PROJECT>-<PHASE>-<YYYYMMDD>-<PURPOSE>` session name. Incident names use
`<PROJECT>-INCIDENT-<YYYYMMDD>-<PURPOSE>`.
Inspect exact executable paths and command lines before terminating any process.
Never terminate a process by name or interfere with another project's runtime.
