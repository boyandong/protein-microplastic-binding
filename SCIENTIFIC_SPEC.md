# Customer recommendation contract

Expanded-reference update (2026-10-17):14entries(old5+9new),3newstudies52condition
rows. Whole-sequence vs all-window directions differ: ITC HCAII/HCAI0/3vs3/3;
activity-derivedfamily9/20vs19/20;plateaumass/area1/6vs3/6. Repeatedconditions,
relatedconstructs and different endpoints are not independent trials; no pooled
accuracy or95%success claim. Qualitative screen7supported/7unknown,not7negatives.
C0 raw-panel ranks4/14whole,4/14allwindow,11/14noCPdiagnostic;oldscoreunchanged.
No new method selected or validated by these post-result comparisons. Read
docs/product/PEPBD_REFERENCE_EXPANSION_RESULTS.md for mapping and condition limits.

Latest external check (2026-10-17): one matched-condition retrospective protein
direction from Shikiya2013 is reversed by fixed whole-protein ESM ensemble and
both window diagnostics (observed lysozyme>BSA;predicted BSA>lysozyme). Prior
paper exposed,reference constructs only,one comparison; no global accuracy claim.
This is evidence against directly using current full-protein proxy ranking as
actual adsorption-fraction ranking under those conditions. C0rank2/5is exploratory.
Read docs/product/PEPBD_EXTERNAL_PROTEIN_RESULTS.md before teacher/product claims.

Current evidence update (2026-10-17): full PS source405828 sequences are connected
under transitive Hamming<=2; earlier sampled-pool isolation is not full-source
independent-family validation. Fixed simulation-ranking ESM advantages remain
conditional descriptive evidence. Strict recorded-order fresh-pair test has zero
eligible pairs,not evidence of no order effect. Fixed5protein audit gives exposed
C0rank2across views,but all5whole proteins are out of task domain; particle size,
pH,salt and surface are absent from the head. Read PEPBD_FOLLOWUP_RESULTS before
claiming protein applicability,mechanism or customer efficacy. No wet data added.
Official-reference identity audit verifies104aa query exactly equals C0HKC5/Mo-CBP2,
but the UniProt entry is flagged Fragments. Reference identity does not establish
natural full-length completeness or confirm the actual experimental construct.

Version: customer-rules-1.0; frozen implementation mandate: 2026-10-08.

User priority clarification (2026-10-17): teacher expects actual AI use,
explanations beyond traditional prior features,and preferably recommendation of
C0HKC5. Success is an exploratory real-protein recommendation/explanation case,
not guaranteed adsorption or forced recovery of C0. Existing simulation fits and
generated12mer panels are supporting evidence,not completion of this mandate.
Contrast learned order/local-sequence effects with simple composition and separate
model explanations from experimentally supported mechanisms. Keep C0 as an exposed
known-positive case,never a new blind test or target for outcome-driven tuning.

## Target

Recommend a short, feasible material testing list for an actual supplied protein
sequence under stated conditions. This is not a calibrated adsorption predictor.
Direct adsorption means protein association with particles, not particle removal,
corona enrichment, aggregation or a simulation energy.

## Decision rules

Keep evidence assessment and compatibility assumptions separate from customer
availability, relative cost and maximum number of combinations. Published evidence
is comparable only after endpoint, polymer, form, surface, sequence and conditions
are checked. Missing conditions cannot earn an exact-match label. Evidence based on
a reference sequence is not proof of an experimental construct. Negative evidence
requires a reviewed observation, not a missing record. Count independent studies,
not rows. Conflicting close evidence prevents confident prioritisation.

Compatibility is an explicitly unvalidated sequence-composition heuristic: apolar
fraction >= 0.25 may justify a first contact test with a nonpolar backbone; aromatic
fraction >= 0.05 may justify a test with an aromatic polymer. These are engineering
thresholds, not empirical effect sizes. They do not estimate exposed patches or
affinity. Missing zeta disables the electrostatic judgment. Zeta is never silently
converted into true surface charge. Strong salt screening is flagged at >= 0.1 M;
the threshold is a rule assumption, not a universal physical boundary.

Do not force a strict scientific ordering among materials with the same support.
Customer cost preferences may break a scheduling tie, and the reason must be shown.
Unknown charge produces conditional decisions and sign-scenario checks, not a
fabricated nominal value or statistical confidence interval.

## Acceptance and release gate

Before claiming predictive validity, freeze a prospective multi-protein,
multi-material test panel, baseline sequences/features, material-only ordering and
random-selection baseline. Evaluate hit rate / useful decisions at fixed test budget.
Hold out studies and sequence-homology groups; withhold query observations during
evaluation. One protein's success does not validate a sequence-input tool.
The initial release is a local decision-support prototype, with empirical validation
pending. Existing Gate P/P2 and PM-1 results do not validate this product.

## Active backend requirement — 2026-10-10

The user requires deep learning in the actual decision path and demonstrable
customer utility. The frozen customer-rules-1.0 prototype remains a baseline; it is
not the final product contract. No trained adsorption model or empirical release
pass is implied by this requirement. A learned successor must register its real
training labels, backbone and task-head weights, source/sequence-group splits,
material/condition coverage, decision influence and independent customer evaluation.
Do not modify historical frozen experiments to meet this new product requirement.

## PepBD authorised local pilot — 2026-10-16

The user explicitly authorised a small local simulation pilot after audit. Its
contract is `config/pepbd_delta_pilot_v1.json` and its protocol/results are in
`docs/product/PEPBD_DELTA_PILOT_*.md`. This is separate from SEQ-PS-01 and does not
validate real adsorption. Frozen pilot: delta-task gain +0.0601 with interval
crossing zero; global encoder unsupported. Do not tune run01 using test outcomes.
Future server transfer does not authorise current deletion of local data.

## Archived scientific branches

Current local scaling lane (2026-10-17): user authorised the proposed nested
training-size comparison locally. PEPBD-LOCAL-SCALE-01 keeps the ESM mean absolute
architecture/material16/seeds0,1,2 and old train-fitted reference scaler fixed;
new sequence-component-separated holdouts exclude exposed12mer components. Its
ranking/hit endpoints are simulation-only; task improvement does not establish
real-particle screening utility. Read docs/product/PEPBD_LOCAL_SCALE_PROTOCOL.md.

Gate P is INCONCLUSIVE / CLOSED / PARK; no Gate P3. PM-1 returned FAIL under its frozen
rule. B3 is BLOCKED_EXTERNAL with contact stopped. Keep their artifacts untouched.
Known audit issues (PS-corona double-log in PM-0, Gate P2 stability-key overwrite,
PM-1 80%-cell prose) are recorded in docs/product/MIGRATION.md; product uses none of
those statistics as labels or ranking weights.
