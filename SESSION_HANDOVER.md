# MORINGA customer product handover — 2026-10-08

## Latest bounded inference — AstralDIA protein sequences, 2026-10-17

User asked to rank AstralDIA_protein_IDs_and_UniProt_sequences.xlsx in the same
source output directory as peptide table. Completed fixed main100k PS/all3seeds
original scaler, no refit. Main1130protein records and296same-group members ranked
separately;1415unique exact database sequences encoded once and mapped to1426IDs.
Lengths31-5098,47records above1022flagged;all sequences processed in one original
context without truncation, signal cleavage, or favourable windows. All are outside
12mer task domain. C0source104aa EXACT repository sequence,rank210/1130,
PSproxy-.1907904297. This is a new pool rank, not a new confidence or adsorption
probability. Retain Fragment/Precursor and source-protein-group identity caveats.
Tools/astral_dia_protein_ps_rank.py;outputs/astral_dia_protein_ps_ranking/20261017_run01/.
Workbook AstralDIA_PS_protein_rankings.xlsx includes mainTop30,mainfull1130,and
supplement296. Full original sequences,IDs,scores,lengths,fragment tags retained.
Independent PASS: all3heads replay error0,4ESM re-encodings max3.10e-6,bothfull
rankings reconstructed,all1426exported rows/IDs/sequences/scores/flags verified.
Source workbook and frozen model hashes unchanged;all local processes completed.
No remote jobs,training,uploads,deletions,or old experiment changes. Successor
reverify runtime; future scoring requires scope from user. Raw allscores/manifests
and verification preserved with the workbook.

## Latest bounded user inference — AstralDIA peptides, 2026-10-17

User explicitly authorised scoring all sequences in AstralDIA_all_detected_peptides.xlsx
and exporting Top30 rank/ID/sequence/score. This supersedes earlier no-new-inference
scope for this request only; no training. Source is under Desktop/moringa-astralDIA-Result/
outputs/01a04795-3a37-77d1-9177-255cddcb5716/.4029detection records map to3416unique
7-30aa core sequences; score each once. Frozen ESM-MATERIAL-MAIN-100K-V1, PS assumed
from project context, original scaler/all3seeds/whole-sequence mean; lower proxy score
first, exact ties by originalPEPID. No charge/modification or abundance effects.
Outputs: outputs/astral_dia_ps_ranking/20261017_run01/ contains source hash, input
mapping,features,allseed predictions,allrankings,Top30xlsx and independent verification.
OriginalPEPID and ProteinID retained. C0HKC5 in source is parent ProteinID for three
detected cores,NOT a104aa sequence row:IPAICNLQPMR11aa rank142;QQFQTHQR8aa rank843;
QAVQLTHQQQGQVGPQQVR19aa rank3163. These cannot be conflated with prior104aa C0 scores.
User was informed; workbook has separate C0detected-peptide tab. No104aa reference
was inserted into original peptidome ranking, no source or frozen experiment changed.

CURRENT EDITORIAL CLARIFICATION (2026-10-17): user meant remove only the requested
comparator, not the architecture or substantive figures/tables. Supersedes older
no-figure instructions below. Paper version2: outputs/paper_freeze/exploration_v2/;
paper_materials.md combines methods,3readable tables,C0case,3figures and captions.
Figures: actual frozen ESM-material architecture; composition comparison/ranking
and PS top50; complete14-entry primary ranking with C0highlight. PNG plus SVG.
Tables: model/composition comparison; four conditional gain intervals; full pool.
Figures based on existing code/results only; no new inference/training. v1 intact.
Next actions are manuscript editing only. Recommended writing session unchanged:
MORINGA-PAPER-20261017-WRITING; reverify v2 manifest on entry.

LATEST PRESENTATION UPDATE (2026-10-17): user explicitly removes LSTM information
from this paper package and rejects the two defensive figures. Current bundle
outputs/paper_freeze/exploration_v1/ now has neither; raw experiments retained
separately. Do not run the two superseded draft builder/plot scripts, which would
restore removed content. No new training/scoring/figures. Older directives below
to include comparator or figures are superseded for current deliverables.

## CURRENT — EXPLORATION CLOSED / PAPER WRAP-UP, 2026-10-17

Objective: ONLY freeze and present existing evidence for teacher's three requests;
user explicitly stopped all further experiments including P1. Older active/next
sections below are historical; this paragraph supersedes them.

Frozen decisions: main ESM-MATERIAL-MAIN-100K-V1, original scaler and all3seeds;
14-entry reference pool; whole-sequence primary, all-window secondary, noCP only
diagnostic. No favorable-view selection or C0 tuning. Paper bundle version
outputs/paper_freeze/exploration_v1/ includes copied main weights, full candidate
sequences/roles/scores, methods/results drafts, comparison tables and figures.

Verified state/scientific evidence: composition controls support conditional
simulation ranking gain .031-.035; C0 ranks4/14,4/14,11/14, previously known user
reported positive, actual assay construct unconfirmed. Negative external directions
retained, including old Shikiya. No validated real-protein predictor or mechanism.
P1 ALREADY completed before stop instruction: six fits, independent PASS203 prior
files unchanged, zero prediction replay difference. LSTM ensemble rho .746638 vs
ESM .714929; ESM-LSTM -.031709, conditional95CI [-.049641,-.012267]. Keep this
completed negative comparator visible; no new experiment authorized. Source-based
PyTorch reimplementation, not exact paper/TensorFlow replication. P1 original
protocol used word commit for archived SHA; GitHub API says tree SHA; paper bundle
provenance note corrects wording without editing frozen scientific records.

Unknown/contaminated: same-source inspected simulation tests; full PS Hamming2
source graph connected; reference variants are not independent proteins; unseen
family/condition transfer and physical adsorption accuracy unknown. Incomplete
matched-condition audit remains superseded, never claim complete. No new lab data.
External runtime: last training/evaluation sessions95877/68075 completed exit0;
no pending experiment or server. Successor must recheck runtime and artifact hashes.
Worktree: HEAD81634e8479558281815554e804b85115612a35ef; preexisting user edits retained;
no commit/push/deletion/deployment; preserve B3 drive_status.json.
Next actions: editorial review of bundle and write manuscript from frozen evidence.
Do NOT: retrain/rescore/add baselines, hide LSTM, call rank reliable adsorption,
label unknown negatives, pool dependent external pairs into an accuracy, force C0.
Session health: intentional user interruption had no unknown tool outcome; research
phase closed. Recommend fresh session MORINGA-PAPER-20261017-WRITING with this
handover and bundle manifest. Do not reopen completed experiments automatically.

## CURRENT ONLY TASK — P1 PS LSTM vs ESM, 2026-10-17

Latest direct user scope: ONLY P1 small equal-data/equal-split/equal-metric LSTM
baseline; no2025generation,modelcatalogue or rescue ifLSTMbetter. Config/protocol:
config/pepbd_p1_lstm_v1.json /docs/product/PEPBD_P1_LSTM_PROTOCOL.md.
PS10ktrain,original500val/1ktest,seeds0/1/2,one2026source-basedLSTM64/32/32 and
sameexistingESMencoder+InteractionHead trainedPS-only10k. Original100k pooled
heads have extra material data and cannot be equal-data comparator; remain frozen
in outputs/esm_material_frozen/main_v1/. All6fitsbeforetest;MSE/Adam fixed.
Prior matched-condition audit INCOMPLETE_SUPERSEDED_BY_USER: no completedresults;
known FP32batch difference1.49e-6 documented,subsequentJSONnumpyboolserialization
failed. Scope explicitly narrowed before fixes; doNOTresume it or claim complete.
No unknown process outcome/crash; author-source download processes completed.
2026source snapshot3d6bf0d386ecf3a5f05324138bfb8d31ae16b49c archived;2025source
also downloaded/read but NO2025training/generation authorised in latestscope.
Next: implement/runonlyP1,independentlyverify,reporteitherwinnerandstop.
Externalruntime currentlynone; successor recheck. HEADunchanged,usereditsretained.
Sessionhealth:newrestrictedphase,handoverupdated;afterP1use
MORINGA-P1-20261017-LSTM-ESM-RESULTS if continuing in a new session.

## Active reference expansion — 2026-10-17

COMPLETED/PASS: outputs/pepbd_reference_expansion/run01/.14reference entries,
9new,old5scoresincludingC0EXACTLYreused;2302newsequencequeries.3newstudies52rows,
50populated+2missing. PrimaryPDFtables visually reviewed+independently extracted,
XMLlabelschecked,officialmaturechains/mutations/windowsreplayed,encoder6singletons
and3headpredictionsreplayed,oldprotectedartifacts+329historyunchanged. Allprocesses
finished exit0,no external runtime retained. No training/server/deploy/wetexperiment.
Scientific evidence: ITC HCAII/HCAI3conditiondirections whole0/3,allwindows3/3;
2reporterrorrangeseparatedconditions sameoutcome. Activity-derivedsamefamily20
directions whole9/20,allwindows19/20,not20independenttrials/not95%adsorptionaccuracy.
Brzozowska plateau6directions whole1/6,allwindows3/6; differentperproteindoses at
plateau,notaffinity. Nasir14rows7positive-supported/7UNKNOWN (notnegative).
BSA/lysozymeplateaurank reversesbuffer/pHcontexts;modeldoesnotreceivetheseinputs.
C0oldscoreunchanged,raw14entrydescriptiveranks4whole/4allwindow/11noCPdiagnostic;
panelhasrelatedvariants/diagnosticentries,not14independentproteins. No favorableview
or variant chosen. New sourcefiles under protein_reference_expansion_20261017/.
Unknowns: fullassayconstructs,PTMs/assemblies,independentfamily/conditiontransfer,
whetherwindowmeanbenefitpersistsoutsideHCAfamily. HCApublishedC206S numbering maps
soleCys in currentreference;keepdiscrepancy. BetaLGA/Bboth;CalbindinWTdiagnosticonly.
Nextactions: preserveexpandedexternalset;seekcross-familycondition/constructresolved
measurements before adaptation/modelselection. Explain outcomes in plain Chinese.
DoNOTpoolallconditionpairsasindependentaccuracy,callUNKNOWNnegative,turn19/20into
95%success,claimwindowmethodvalidated,orselectonC0. HEADunchanged,userB3preserved.
Sessionhealth: phasecomplete,handoverready;recommendedsuccessor
MORINGA-REFERENCE-20261017-EXTERNAL-VALIDATION. No incident or pending process.

User explicitly requests more reference experiments; expand beyond one empirical
pair. New authorisation supersedes earlier stop/no-extra-query scope for fixed
PEPBD-REFERENCE-EXPANSION-01 only. Config/protocol under config/ and docs/product/.
Primary sources retrieved:Nasir2015PMC4551901XML,Brzozowska256page thesis chapter2,
Assarsson2016 original7pageOA PDF (publisher publictext also crosschecked),official
UniProt6newreferenceJSON. Three new studies,not independent pH/size trials. Freeze
tables and mappings before prediction,do not use Table2dashes as negatives.
Old5protein scores/C0 reused,no refit or C0selection. HCApublishedC206S numbering
discrepancy maps soleCys in currentcanonical,flag as reconstruction; betaLGmixture
A/B handled with both reference variants;Calbindinclone unresolved. Historical
results preserved. Next:prepare/freeze,score,independently verify,explain plainly.
Session health:new empirical-reference phase,handovers refreshed; finish this
bounded expansion then use MORINGA-REFERENCE-20261017-EXTERNAL-VALIDATION next.

## Latest completed follow-up — external protein direction, 2026-10-17

Objective/user authorisation: autonomous analysis and follow-up while user sleeps,
without per-experiment questions. Computational chain and subsequent bounded
primary-source discovery are COMPLETE. New verified outcome: same-condition
Shikiya2013 lysozyme>BSA adsorption fraction is reversed by previously frozen
100k whole-protein ensemble and both window diagnostics. No new inference/fitting.
Primary scores lysozyme.1544896,BSA-.2868547,lower favoured;2/3seeds reverse,
allwindow/noCP3/3reverse. Operational fraction at equal mass concentration is not
intrinsic affinity. One old/exposed paper,commercial assay constructs unconfirmed,
not blind or general accuracy estimate. All views reported,no favourable-seed rescue.
Read docs/product/PEPBD_EXTERNAL_PROTEIN_RESULTS.md and
outputs/pepbd_protein_external_direction/run01/{results,verification}.json.
Six primary-source candidates recorded in outputs/pepbd_external_source_inventory/run01/;
two accessible primaryPDFs archived under data/customer_sources/protein_external_20261017/;
two promising fulltexts unresolved,not evidence that no benchmark exists.
Frozen decisions: all old model/results preserved,C0input unchanged,all3seeds,
no model/window selection,no wet outcomes,unknown labels not negatives.
Verified state from prior stages: C0rank2/5acrossfixedviews,reference identity exact
but official104aa entry flaggedFragments; all5queriesoutoftaskdomain. FullPS
Hamming2graphsinglecomponent;one-step disconnected subsets stillfavourESM,
posthocdescriptive,not newfamily/physicalvalidation. See below for exact evidence.
Unknown: actual C0 assay construct,fullnatural sequence completeness,comparable
real mult-protein labels,conditions needed for transfer and screening efficacy.
External runtime: all stage processes and source downloads completed exit0,no
background process/server. Any successor MUST reverify files/checkpoints/runtime.
Worktree: HEAD81634e8479558281815554e804b85115612a35ef;pre-existing user edits remain,
including B3status;no commit/upload/deploy/delete. Historical329files preserved.
Next actions: resolve construct/condition-matched primary data and freeze an
empirical comparison before any adaptation training; organise teacher answers
around proven simulation gains,exploratory C0priority,and current real-case limit.
Do NOT retrain against this pair,claim general protein utility from C0rank,report
0percent overall accuracy,or use unknown constructs as valid exact labels.
Session health: this is a meaningful phase boundary. Handover is ready; recommend
next session MORINGA-EMPIRICAL-20261017-PROTEIN-APPLICABILITY. No crash/unknown outcome.

## Active autonomous follow-up — 2026-10-17

COMPLETED: both predeclared experiments and an analysis-driven independent graph
audit plus descriptive split-impact analysis. Read docs/product/PEPBD_FOLLOWUP_RESULTS.md.
Recorded-order stage:0eligible pairs,PASS_INSUFFICIENT_PAIRS;no predictions/refits.
FullPS405828 source has1Hamming<=2component,73856Hamming<=1components,exact edge
certificates independently solved. Prior full-source family independence now fails
that graph criterion;no direct-target-leakage conclusion. One-step connected
training-component fractions originaltest27.9%,newA24.3%,newB25.5%; disconnected
newA/B subsets ESM still above both composition controls,post-hoc descriptive only.
Protein audit PASS: fixed C0+4UniProt exact mature references;1093queries with all
windows and16shuffles/protein. C0ranks2/5in3fixedviews,1/2/2acrossseeds. All5whole
protein feature geometries above99th percentilePS12merreference; C0noCPcoverage22/93.
Native-order preference occurs for other proteins too,not a C0 mechanism.
Additional identity audit PASS: existing104aa query is EXACT official C0HKC5
reference,Mo-CBP2; UniProt flags this entry Fragments. Verified reference identity,
not confirmed natural full-length or experimental construct. Protein comparison
pool should be described as4mature reference proteins+1C0reference fragment.
No replacement/rescoring in this source-only audit. Sources JSON retained.
Verified preservation:329historical files,all protected older outputs unchanged.
External runtime: orderprep/score/verifier,proteinprep/score/verifier,connectivity
audit and impact analysis ALL completed exit0; no background process/server.
Source retrieval:4officialUniProtJSON in data/customer_sources/protein_domain_20261017/.
Worktree: sameHEAD81634e8479558281815554e804b85115612a35ef; user edits retained,no commit.
Remaining unknowns: exact experimental C0 construct,condition-matched full-protein
ranking,physical mechanism and prospective utility. Customer rule backend remains.
Next action: bounded computational phase is complete; prepare construct-resolved
empirical comparison rather than further same-library model selection. Do NOT
forceC0,use shuffles as negatives,relabel geometric percentiles as probabilities,
claim old fresh holdouts independent full-source families,or overwrite old runs.
Session health: phase-end handover refreshed; next phase should use a new session
MORINGA-EMPIRICAL-20261017-PROTEIN-APPLICABILITY. No crash/interruption incident.

Objective: user is going to sleep and explicitly authorises follow-up experiments
and analysis without individual confirmation. Frozen chain in
config/pepbd_followup_v1.json and docs/product/PEPBD_FOLLOWUP_PROTOCOL.md:
1) recorded equal-composition PS12mer pair test; 2) fixed five-reference-protein
applicability and aggregation/shuffle audit,including existing104aa C0 input.
Use fixed100k ESM and composition heads,no fitting. Phase2 is warranted regardless
of phase1 sign; no outcome-driven substitution or selection. This direct user
authorisation supersedes earlier prohibitions on additional inference for this
specific protocol. Old experiments remain frozen. Do NOT force C0 rank,select best
windows,call shuffles negatives,claim mechanism/adsorption efficacy,upload/deploy.
Verified incoming state: composition controls complete/PASS; HEAD81634e8479558281815554e804b85115612a35ef;
pre-existing user modifications retained. New stage order_prepare is starting;
successor must recheck external processes and never blindly retry started stages.
Unknown: actual C0 construct,whole-protein transfer and physical utility. Next:
complete2experiments,independent audits,plain-language synthesis; stop at this
bounded phase endpoint. Session-health: new phase with handover refreshed,no
incident or unknown process outcome. Suggested successor:
MORINGA-INTERPRETATION-20261017-PROTEIN-APPLICABILITY.

## Active experiment — composition controls, 2026-10-17

Objective: user explicitly authorised PEPBD-COMPOSITION-CONTROL-01 and said continue.
This supersedes inventory-only status below. Protocol/config/runner are frozen
before preparation in outputs/pepbd_composition_control/run01/. Same original
100k train/2k validation; fixed ESM heads; two nonlinear composition controls,
three seeds each; two new 4k holdouts isolated from prior exposed components.
All six fits must finish before fresh metrics. No C0 rescoring, architecture
search, server/upload/deletion or teacher-facing forced success. Current phase
is local preparation, then fit/encode/evaluate and independent verification.
Frozen older evidence remains unchanged. External processes must be rechecked
by any successor; do not retry a started stage blindly. Repo HEAD at preflight:
81634e8479558281815554e804b85115612a35ef; working tree already has user changes.
COMPLETED and independently verified PASS. All6fits frozen, all9head predictions
replayed; fresh8k test split/sequence isolation, source medians, bootstrap and
preservation checks passed. ESM equal-material Spearman A/B=0.764814/0.758351;
same-body composition=0.733866/0.725269; matched-head composition=0.729330/0.726104;
ridge=0.729553/0.721001. All4primary difference95%CI lower bounds >0.
PS ESM=0.699538/0.687708; top50simulation-quartile hits48/44 versus same-body48/40,
matched-head47/41,ridge46/43. Modest ranking benefit,not adsorption success rates.
Parameter matching refers to task heads,not the frozen35M encoder. Controls are
fixed networks,not exhaustive optimization over all composition models.
Read docs/product/PEPBD_COMPOSITION_CONTROL_RESULTS.md and run verification.json.
External runtime: all preparation/training/encoding/evaluation/verifier processes
completed with exit0; no server or background worker retained. Successor reverify.
Unknowns: physical adsorption, full-protein transfer and exact source of sequence
signal remain unknown. No C0 rescoring or new wet experiment.
Next actions: explain bounded exploratory evidence and limits; this model-comparison
phase can stop. Define a separate interpretation/protein applicability phase before
any extra fitting or query scoring. Do not infer authorization for more experiments.
Do NOT tune against holdout results or force C0 positive. Phase-end suggested
next session name: MORINGA-EXPLORATION-20261017-SYNTHESIS. No incident recorded.

## Active handoff — teacher objectives realignment, 2026-10-17

Latest steering: user explicitly values continued exploration before packaging
teacher-facing answers. The previous reply narrowed too quickly to C0. Current
request is an honest inventory of achieved evidence,missing pieces and appropriate
exploratory stopping depth;no additional training is requested by that inventory.
Teacher's3goals remain eventual objectives,not a reason to erase or prematurely
end the exploratory lane. Existing synthetic panel remains useful as hypotheses,
not experimental evidence. Prior model fits and all frozen outcomes remain intact.

### Objective / Direct user clarification

User says the current proxy fit and prospective peptide list are insufficient for
the teacher's expectations. Exact three points confirmed by user:
"使用AI 有别于传统先验特征的解释 C0HKC5最好被推荐".
User wants readable explanations in chat,not lengthy reports. Return the main lane
to actual protein input,learned recommendation,sequence-based explanation,and an
honest C0 known-positive case. Artificial12mer panel remains an auxiliary completed
exploration;no more generated peptide pools as the primary deliverable.

### Verified state / Frozen decisions / Scientific evidence

All old runs remain frozen. Local100k-budget neural heads exist and show improved
same-source simulation ranking;full protein/real adsorption transfer unknown.
Read actual src/psbinder/product/{core,cli,server}.py before integration: current
customer recommendation entry still calls compatibility rules and no neural head.
Independent neural research scripts are not an integrated learned customer flow.
Order-matched peptide diagnostics show model sensitivity,not new physical mechanism.
Current per-material scaling cannot directly rank materials for one protein.

C0 repository candidate is104aa;actual experimental construct not reconfirmed.
User-confirmed1umPS adsorption remains a fact. C0 is known/exposed,not blind.
"最好被推荐" does not authorise choosing a model,window,threshold or fit to force
C0 high. No C0 inference or training occurred in this realignment turn.

### Next actions

1. Define the actual-protein PS comparison pool around available/construct-resolved
   sequences. Clearly mark measured positives/weak records/unknowns;random sequences
   or shuffles cannot supply negatives. Fix the pool before evaluating C0's rank.
2. Freeze a separate C0 applicability/rank/explanation audit before any new inference.
   Do not interpret fragment scores as full-protein adsorption or choose favorable
   windows. Locate length/residue/construct and target-domain limitations honestly.
3. Define learned sequence/ordering contrasts against composition and reproducible
   model explanation checks;these produce testable hypotheses,not verified causal
   adsorption mechanisms. Review whether actual empirical labels are needed for
   protein transfer rather than adding simulation volume or modules automatically.
4. Integrate an explicit exploratory learned decision path once its scope/model is
   fixed;do not imply existing customer UI already uses the new heads. First support
   within-PS candidate ordering;common-material goal remains,but raw cross-material
   standardized proxy scores are not a valid shortcut.

### Unknown / External runtime / Worktree

Actual teacher acceptance detail beyond those three points,actual C0 construct,
available complete-protein comparison pool and actual assay resources remain open.
No background computation started this turn;previous processes completed. Runtime
and hashes must be reverified before new work. Actual repo C:/Users/董伯言/Desktop/AI
moringa,HEAD81634e8479558281815554e804b85115612a35ef. Allprevious changes retained;
this turn edits onlyAGENTS,SCIENTIFIC_SPEC,andhandover. No commits/upload/deletion.

### Do NOT / Session hygiene

Do not force C0 positive,claim synthetic peptides complete protein validation,
replace explanations with prior-feature stories,call attribution causality,or
reopen old scientific lanes. At this strategy/real-protein phase boundary use
MORINGA-PROTEIN-20261017-C0-EXPLANATION as suggested successor;repo is long-term
truth,successor rechecks external runtime. No incident occurred.

## Archived handoff — exploratory candidate panel COMPLETE, 2026-10-17

### Objective / User mandate

User asked to continue exploratory work, with promising recommendations rather
than certainty and readable in-chat analysis instead of long reports. Prepared
PS-EXPLORATORY-PANEL-01: small unmeasured12mer panel. Actual complete-protein
recommendations remain the eventual goal; this narrow panel is a bridge within
the available simulation-training domain, not a replacement of that objective.

### Frozen decisions / Verified state

Config config/ps_exploratory_panel_v1.json and
docs/product/PS_EXPLORATORY_PANEL_PROTOCOL.md frozen before prediction. Generated
256composition families x4permutations=1024full12mers over18training-supported
residues,noC/P,min5distinct residues,maxsame-residue run3. All survived reference
Hamming<=2 component exclusion; reference set includes entire106klocal-scale
records plus prior exposed12mers. No source simulator target lookup or training.
100k-budget endpoint is the previously planned budget endpoint,not a test-selected
winning model; all3seeds averaged.1k/10kheads only sensitivity diagnostics. No C0
or literature rescoring. Every experimental binding label remains UNKNOWN.

Output outputs/ps_exploratory_panel/run01/:
candidate_cards.md,candidate_panel.csv,candidate_panel.fasta,selected_panel.json,
fullpool manifest/features/all9head predictions,paired_order_diagnostics.json,
verification.json. No purchase,wet test,server,upload,delete or deployment.

### Scientific evidence / Hypotheses

Priorities A1 WARMEFSLWWIQ,A2 VIRNIIYWAWIR,A3 WHGHRIMEWRQE are ranks1/2/3 in
the1024pool; eachseed ranks them within top1%. All are also favored by composition
ridge,so their selection alone does not prove a unique ESM discovery. W/aromatic
enrichment is an observed proxy preference,not demonstrated adsorption mechanism.

Paired controls B1 WWFWMLIRAQSE matches A1 composition;B2 IRWIIINARWVY matches A2.
Both also rank within top2% approximately,not negatives. A1-B1ensemble proxy delta
-0.98034,all3seeds same sign;1k/10khead deltas+0.04933/+0.09083 (opposite sign).
That order-preference reversal after expansion is an untested hypothesis worth
checking physically,not proof the larger model's order preference is correct.
A2-B2 delta-0.63241,all3seeds same sign;allrungs prefer A2.

Random slots selected BEFORE inference: R1 HANDMTFQMAWT(poolrank425),
R2 SAGRSLQFIIWK(poolrank25). Do not replace random slots based on scores;random
is not a negative label. Disagreement D1 IKKKQSWRQQLS: ridge rank about22nd
percentile,ESM about67th;use as disagreement case,not a known failure.

### Unknown / Construct and measurement limits

No measured binding,solubility,aggregation,stability,synthesis purity or physical
assay outcome. Proposed construct is standardL12mer,freeN/freeCcarboxyl,noFAM/
fusion. Simulation terminal/protonation correspondence unverified. Fullraw-library
overlap and foundationpretraining novelty NOT audited;do not claim novel molecules
or blind validation. No literal proteins/full fusion constructs in this panel.
Actual1umPS batch/surface,buffer,concentration,analytical recovery and endpoint
must be specified before wet tests. Model score/relative rank is not probability.
Preserve C0's user-confirmed1umPS adsorption fact;query construct remains assumed.

### Verification / External runtime — successor MUST reverify

2targeted selector tests PASS (random slots,unknown labels,matched composition,
priority criteria,and no threshold relaxation when consensus absent). Independent
all9heads replay maxerror0;4singleton ESM encodings maxerror4.77e-7;ridge exact;
selector/random slots/compositions/diversity checked. Independent three4mer-block
check2955candidate-reference potential pairs: no Hamming<=2 overlap. Selected
nearest reference distances A1/A2/A3/B1/B2/R1/R2/D1=6/6/5/5/7/6/5/7.
129preexisting artifacts and329historical hashes unchanged;4rawsource hashes PASS.
Local CPU D:/moringa-venv/Scripts/python.exe,allprocessescompleted,no remote work
or dependency changes. Successor must reverify weights/scaler/encoder/worktree and
exact process ownership;old UI runtime unverified.

### Worktree / Next actions / Do NOT

Actual repo C:/Users/董伯言/Desktop/AI moringa,HEAD81634e8479558281815554e804b85115612a35ef.
All prior uncommitted changes retained,including protected user B3 status. Added
exploratoryconfig/protocol/generator/verifier/2tests/isolatedoutputs;updatedAGENTS
andhandover. No commit/push/worktree change. Next is fixing actual available
constructs/particle/assay for this panel,or obtaining an actual complete-protein
candidate list if user prefers that track. Do not silently substitute peptide
success for full-protein utility;no wet work has occurred. Do not generate another
pool/search a model to make preferred sequences win,call controls negative,claim
causal mechanism/probability/customer savings,or reopen frozen scientific lanes.

### Session hygiene / Suggested successor

Candidate preparation phase complete;no incident. Use
MORINGA-PS-20261017-PANEL-EXPERIMENT for actual assay preparation. Handover complete;
repo is long-term truth;keep in-chat explanations plain and concise.

## Archived handoff — local learning curve COMPLETE, 2026-10-17

### Objective / User mandate

User clarified the product goal: recommend promising candidates for exploration,
not guarantee adsorption. User explicitly chose local execution of the proposed
fixed-model expansion. PEPBD-LOCAL-SCALE-01 is now complete and frozen. Read
docs/product/PEPBD_LOCAL_SCALE_{PROTOCOL,RESULTS}.md and
outputs/pepbd_local_scale/run01/{inputs,results,verification}.json.

### Frozen decisions

Same ESM35M frozen residue-mean backbone,material16,18,145parameter absolute head,
seeds0,1,2all averaged; old train-fitted feature/target scaler kept fixed and copied
identically into new run for portability. New balanced nested total train sizes
1k/10k/100k; common2kvalidation/4ktest. No new network,delta/global module,seed/
threshold search or old query rescoring. No test-selected winning model size.
All9heads,baselines and histories retained; all fitted before test metrics.

### Verified state / Scientific evidence

Four local source tables43,680,488bytes,2,322,985recorded simulation rows. Sampled
40kunique material-sequence records/material by fixed hash independent of target;
source duplicate scores aggregated by median. Global Hamming<=2components across
sampled pool plus1,215exposed12mers;816sampled records excluded by exposure component.
Both old and current literature/C0 observations were excluded from model selection.
Full retained106ksequences encoded locally; pooled FP32 cache203.52MB.

New test equal-material Spearman1k/10k/100k=0.74144/0.75886/0.78648; corresponding
ESM MAE0.51773/0.49681/0.46020. Composition ridge Spearman0.73484/0.75564/0.75551.
PS Spearman0.67087/0.69749/0.73405; PS top50favourable-simulation-quartile hits
41/42/47,composition38/40/40,random12.5. Supports sample-volume benefit in this
fixed simulation setting; not physical adsorption94%accuracy or customer utility.
No confidence interval or independent-study claim;3seeds are not3studies.

Independent audit PASS: full-source hash sample/medians recreated; alternative
three4mer-block method checked73,520cross-role candidate pairs with no Hamming<=2
leakage; balanced nested subsets; test-targetNaN poisoning leaves fitting inputs
unchanged;4singleton ESM re-encodings maxerror5.96e-7; all9checkpoint prediction
replays maxerror0; ridge augmented normal equations maxerror1.32e-12; independent
rank/tie/random metrics exact.8related software tests pass.68prior PepBD/C0 artifact
hashes plus329historical files unchanged,including original B3 drive_status.json.
CSV/Chinese learning-curve PNG and results report visually checked.

### Unknown / Limits

All labels remain recorded simulation scores,12mers,noC/P. No trajectories,remote
homology or full-library component guarantee through unsampled intermediates.
ESM pretraining novelty unknown. Same-source simulation test cannot validate
protein/particle/environment transfer. Separate per-material scaling forbids
direct cross-material adsorption ranking. Do not count top-quartile simulated
hits as wet-lab successes. Prior PS-film three-peptide audit remains mixed and
retrospective; user-confirmed C0 adsorption on1umPS remains fact.

### External runtime state — successor MUST reverify

All source retrieval,preparation,encoding,fit,evaluation,verification processes
completed. No Python background job found at final check; old UI runtime unverified.
Existing D:/moringa-venv/Scripts/python.exe CPU torch2.14.0,Python3.11.13; runtime.json
records other versions. No dependency installs,CUDA changes,server,upload,deletion
or deployment. Intel i7-13650HX,about24GBRAM; freeRAM stayed around11GB during fit.
Measured stages: preparation52.9s,106kESM encoding353.9s,allfits143.9s. Local CPU
sufficed for this workload; do not infer a server need merely from raw row count.

### Worktree state

Actual repo C:/Users/董伯言/Desktop/AI moringa; saved AI molinga folder is not repo.
HEAD81634e8479558281815554e804b85115612a35ef,alloriginal changes preserved. Added
config/pepbd_learning_curve_v1.json,local-scale protocol/results,runner/verifier/
report tools,3targeted tests and isolated outputs/pepbd_local_scale/run01. Updated
AGENTS/SCIENTIFIC_SPEC/handover; no commit,push,worktree switch or old result change.

### Next actions / Do NOT

Use this learning curve as evidence that the small pilot did not exhaust the fixed
model's simulation learning. Keep all rungs frozen; do not automatically run full
2Mdata or search architecture. Recommended next is a predeclared candidate panel
with high/low network ranks,simple-rule and random exploration slots,plus exact
construct/particle/condition/measurement provenance. Existing wet-panel proposal
is available; it has NOT been performed or ordered. Product may explore potential
recommendations without claiming certainty; low rank is not a discard criterion.
Do not use inspected old/test/C0 results to pick a head,force C0 positive,claim
cross-material probabilities,upload/delete/deploy,or reopen old scientific lanes.

### Session hygiene / Suggested successor

Local expansion phase complete; no crash/tool-interruption incident. For a new
real-candidate/wet phase use MORINGA-RECOMMEND-20261017-PROSPECTIVE-PANEL. Reverify
external runtime,encoder/model/scaler hashes,worktree and physical construct state.
Repo is long-term truth; retain this session as the completed audit/learning record.

## Archived handoff — authorised local learning curve, 2026-10-17

### Objective / User decision

User clarified that the goal is promising recommendations rather than guaranteed
adsorption, then explicitly chose local execution of the proposed expansion after
the44MB clarification. The4PepBD score tables already exist locally; no download or
server needed. Run PEPBD-LOCAL-SCALE-01 to test whether training data volume helps
the fixed network. This supersedes "only wet panel next" in the older handoff;
the audit verdict and all old experiments remain frozen.

### Frozen decisions

Read config/pepbd_learning_curve_v1.json and
docs/product/PEPBD_LOCAL_SCALE_PROTOCOL.md. Fixed ESM35M mean absolute/material16,
seeds0,1,2,old train-fitted scaler; nested balanced total train sizes1k/10k/100k,
same new2kvalidation/4ktest. Sample40kunique records/material by target-independent
hash; global Hamming<=2 components including exposed12mers, exclude exposed
components, component-hash split. Unsupported rung is skipped without resampling.
CPU only, no new modules/hyperparameter search or old query rescoring.

### Verified state / Scientific evidence

4raw tables=43,680,488bytes, source hashes from old transfer manifest reverified
during preparation. Local OS reports about24GBRAM and12GBfree before preparation.
Existing CPU environment unchanged.3targeted tests pass: signature clustering vs
bruteforce transitive components, tied selection=random expectation, boundary tie
fractional hit handling. Full new prepare is currently running; completed sample,
encoding,fit and holdout results are NOT yet verified. Prior PS audit remains
evidence_insufficient; see archived handoff below.

### Unknown / External runtime state — MUST reverify

Active local command D:/moringa-venv/Scripts/python.exe -X utf8 -u
tools/pepbd_local_scale.py prepare, actual workdir C:/Users/董伯言/Desktop/AI moringa,
exec session20055 in this chat. Successor must inspect exact process/command/output
and frozen files before resuming; session IDs are not portable. No remote task,
upload or deletion. Source trajectory identities absent, family isolation only
guarantees Hamming<=2 among sampled/exposed sequences; pretraining novelty unknown.

### Worktree / Next actions / Do NOT

HEAD81634e8479558281815554e804b85115612a35ef; extensive original modifications retained.
User B3 drive_status.json protected. Added local-scale config/protocol/runner/tests;
updated AGENTS,SCIENTIFIC_SPEC,and this handover. No commit/push/worktree switch.
Finish preparation,encode pooled means,fit all predefined rungs and baselines,
evaluate only after every fit freezes; independent leakage/encoding/checkpoint/
ridge/metric replay and historical protection verification,then write results.
Do not silently rerun a started fit, tune on new/old tests, force C0 positive,
conflate proxy hits with adsorption, upload/delete/deploy,or reopen archived lanes.

### Session hygiene

This is a new scale phase. A future successor should use
MORINGA-SCALE-20261017-LOCAL-LEARNING-CURVE. Current user authorises local progress;
keep checkpoints/manifests and runtime state explicit rather than relying on chat.

## Archived handoff — PS experimental audit complete, 2026-10-17

Protocol/inference dated2026-10-16; final handover crossed midnight Asia/Shanghai.

### Objective and verdict

PS-EXPERIMENTAL-01 completed the authorised public-data audit and feasible local
fixed-model check. Verdict: EVIDENCE_INSUFFICIENT_FOR_PARTICLE_TEST_SAVINGS.
Read docs/product/PS_EXPERIMENTAL_VALIDATION_RESULTS.md, its frozen protocol, and
outputs/ps_experimental_validation/run01/manifest.json before any follow-up.
User wanted real screening utility; that gate remains unpassed. Do not repeat this
evaluation or present it as a successful adsorption predictor.

### Frozen decisions / Verified state / Scientific evidence

Original ESM35M mean absolute/material16/seeds0,1,2 all averaged; no network training,
threshold/model selection, C0 rescoring, or changed old scaler. New protocol and
manifest frozen before fitting one simple baseline or scoring10queries. PS raw
composition ridge alpha1 fitted only180PS train records; no std division; C/P
coefficients zero because absent from train. No phenotype/val/test fitting.

Retrieved PMC12442031 (2025 MAPS-D) XML, original figures and supplement archive.
New primary15mers S3/S5 strong vs S10 weak by same-condition free-FAM PS-coupon
15min wash retention. Exact figure sequences frozen; original chemical constructs
retain FAM not represented by network. Primary3 were absent from old pilot and
old literature/SEQ-PS input exact sequences; ESM pretraining novelty not audited.
Only1study,2directions share S10; retrospective, not blind. Network order S5,S10,S3;
direction1/2; budget1hit1 versus random0.667; budget2hit1 versus random1.333.
Composition hits0/1; aromatic hits0.5/1. No stable random-baseline advantage.

Secondary adds previously-scored LS2/LS6; sensitivity adds fluorescence-confounded
S7. They do not rescue the primary result. New PMC13482935 (2026-08-18) supports
LCI/TA2 Y->E weak variants: both core-only ensemble directions agree, but simple
aromatic counts also agree; constructs/WT exposure exclude utility claims. MacHis
exact sequence remains unavailable, so it was not scored.

Checkpoint replay maxerror0; independent ridge normal equations and exact random/
tie metrics pass; singleton ESM re-encoding4queries maxerror2.69e-6. All68existing
PepBD/C0 artifacts plus329historical protected files unchanged, including original
B3 drive_status.json. No broad test suite rerun: new standalone inference/audit
tools were checked by the numerical replay and provenance checks above.

### Unknown / contaminated state

No particle experimental panel, full-protein utility, calibrated threshold/probability,
quantitative affinity or actual customer test savings. MAPS-D body says all6are15mers
but figure LS2=9,LS6=12; do not invent padding. S7 unusually bright FAM and on/off-cell
and figure/table discrepancies remain; excluded from primary before scoring.
No raw replicate retention tables recovered from supplement (GenBank archive only).
2026supplementary docx request timed out; LCI cleavage termini and TA2 full fusion
unverified. Named weak variants are relative weak binders, not absolute negatives.
C0 user-confirmed1umPS adsorption remains fact; repository104aa construct remains
assumed, not reconfirmed. No task-model changes may use these inspected outcomes.

### External runtime state — successor MUST reverify

Actual interpreter D:/moringa-venv/Scripts/python.exe, Python3.11.13,
torch2.14.0+cpu, numpy2.4.6, transformers5.17.0, CUDA false. Original4workbook hashes,
1100record inputs/cache, encoder weights/config and all3heads/scaler reverified.
Public retrieval, fit and inference processes completed. No remote task, upload,
deletion or deployment. No host crash/tool interruption/unknown outcome occurred;
HTTP403/404 and supplement read timeout were retrieval failures with known outcome.
Old UI runtime remains unverified. Recheck process ownership before any termination.

### Worktree state

Actual repo C:/Users/董伯言/Desktop/AI moringa (saved AI molinga path is wrong).
HEAD remains81634e8479558281815554e804b85115612a35ef; all prior modifications/untracked
artifacts preserved. Added3PS audit tools,3docs,source downloads and isolated run01.
Updated this handover and AGENTS status only; no commit/push/worktree change.

### Next actions

Only next branch is the concrete small wet-panel proposal in
docs/product/PS_WET_VALIDATION_PANEL.md: S3,S5,S10 primary counterexample layer;
LS2,LS6,S7 exploratory extension; same1umPS batch, exact constructs, blinded/random
order,3independent preparation days,predefined analytical QC/endpoint/hit budget.
This is a proposal, NOT performed or ordered. C0 can be a separate process reference
only after actual construct identity is confirmed; not a new held-out utility case.
Before wet experiments, freeze actual particle/buffer/construction/measurement details
and candidate scores. No concrete server workload exists; do not request one.

### Do NOT / Session health

Do not claim screening utility, label unmeasured/shuffled sequences negative, pool
film/fusion/particle or retention/KD endpoints, count correlated directions as
independent, cherry-pick budget1, adjust model/threshold using this panel, or reopen
GateP/P2,PM-1,B3,SEQ-PS-01/oldruns. No deletion,upload,large training or deployment.
Audit phase is complete. At wet validation/new project phase, start a fresh session
MORINGA-PS-20261017-WET-PANEL and reverify external runtime and frozen artifacts.
This session is the completed audit record, not an incident thread.

## Archived handoff — PS experimental validation, 2026-10-16

### Objective and authorisation

User accepted the next step and explicitly asked to open a new session and validate.
Audit public PS direct experimental binding data, build a construct-resolved,
condition-matched strong/weak evaluation panel where possible, and evaluate the
fixed candidate against valid simple baselines and random selection. Complete
feasible local validation; report evidence insufficiency instead of manufacturing
labels. No server needed until a concrete workload establishes the need.

### Frozen decisions

Current candidate: ESM35M mean absolute head, material dimension16, original seeds
0/1/2 averaged. Old runs and all reported results remain frozen. Do not select
models/thresholds using C0, old tests, or the13published literature cores already
scored. New evaluation criteria and any minimal baseline fitting must be specified
before inspecting new evaluation predictions. No large training/search, structure
teacher, automatic migration, deletion, or deployment authorised by this validation.

### Verified state and scientific evidence

Read the three latest updates below plus docs/product/PEPBD_*_RESULTS.md. Current
candidate fits simulation-score proxies, not real adsorption. Capacity16 selected
on reused validation only. Literature five directions agreed, four within LCI;
constructs/conditions mismatched. No real negative panel/calibrated threshold.
C0 repository104aa candidate scored PS+0.05413, no defensible positive/negative
decision. User experimentally confirmed adsorption on1umPS; do not negate it.

### Unknown / contaminated state

Original query construct identity not reconfirmed; pretraining novelty not audited.
No trajectory IDs.12mer/noC/noP simulation task domain differs from proteins.
Literature cores and C0 are retrospective, not fresh blind evaluation. Composition
baseline's C/P std-floor explosion invalidates its external comparison. If building
a corrected baseline, freeze a new experiment and fit on training only; never change
an old scaler under an old checkpoint or infer C/P effects from absent training data.
Preserve adsorption, retention, capacity and affinity endpoint distinctions.

### External runtime state — MUST reverify

Previous local inference/fit calls completed. No remote jobs or migration started;
old UI runtime is not verified. Scientific executable D:/moringa-venv/Scripts/python.exe
is CPU PyTorch; pytest absent there. Existing tests use D:/python/python.exe and
scientific subprocesses. Reverify executable/dependencies/encoder/checkpoint hashes
and any processes before use. Do not kill processes by name or modify dependencies
unnecessarily.

### Worktree state

IMPORTANT: saved app project AI molinga points at C:/Users/董伯言/Desktop/AI molinga,
but actual repo is C:/Users/董伯言/Desktop/AI moringa. Always use explicit actual
repository workdir/absolute paths. HEAD main81634e8479558281815554e804b85115612a35ef;
extensive uncommitted product refactor and new research artifacts. User's original
modified outputs/stage1f/b3/submissions/drive_status.json must remain untouched.
No commit/push/merge/deploy or worktree switch.329protected historical hashes passed
after literature check. Preserve all untracked artifacts.

### Next actions

1. Read AGENTS.md, SCIENTIFIC_SPEC.md and this handover; inspect current files and
   reverify runtime. Read literature challenge report and raw downloaded XML sources.
2. Search primary experimental PS studies for usable exact sequences, weak/failure
   variants, common assay conditions and construct details. Do not turn untested or
   shuffled sequences into negatives. Missing evidence is evidence_insufficient.
3. Freeze a manifest of eligible/excluded records, prior exposure, same-study pair
   relations and endpoints. Separate12mer/core/fusion/full-protein and particle/plate.
   Determine whether any genuinely fresh matched comparison exists.
4. Predefine and execute feasible fixed-model ranking/budgeted-selection validation,
   with an appropriate simple baseline. Any corrected baseline fitting is separate,
   minimal and training-only; no new-phenotype test-driven model search.
5. Produce a concise scientific verdict, limitations, and concrete experimental
   panel if public data cannot support utility validation; update repo handover.

### Do NOT

No tuning to force C0 positive; no repeated fresh-looking test claims on already
inspected cases; no cross-material ranking of separately scaled scores; no percent
adsorption/probabilities without calibration; no false independence of LCI variants;
no reopening GateP/P2,PM-1,B3,SEQ-PS-01; no storage deletion/upload or mass training.

### New session name

MORINGA-PS-20261016-VALIDATION. Prior session becomes the completed local pilot and
retrospective-case archive; continue validation in the new session.

## Latest update — C0 fixed inference, 2026-10-16

User explicitly requested C0HKC5 prediction after the literature check. New isolated
outputs/pepbd_c0_inference/run01/; tools/pepbd_c0_infer.py; report
docs/product/PEPBD_C0_INFERENCE_RESULTS.md. Used repository query_001.fasta104aa
candidate as assumed C0 input, NOT newly confirmed experimental construct. Frozen
ESM35M mean/material16 three seeds; no training, windows, thresholds or model selection.
Scores PE/PP/PS/PET=+0.54376/+0.26323/+0.05413/+0.77391, per-material standardised
simulation proxies, NOT cross-material adsorption ranking. PS seed range
[-0.22343,+0.27662], not a confidence interval. No calibrated positive/negative
decision: does not establish successful recovery of known user PS adsorption.
104aa/noC-P task-domain mismatch remains. Request/input/model/scaler/encoder hashes
recorded before inference,104x480realESM encoded, three heads replay maxerror0.
All local processes completed; no remote jobs/upload/delete. Reverify runtime next
session. Worktree prior state preserved. Do NOT tune to force C0 positive or conflate
this new request with older frozen runs which did not score C0. Next remains matched
experimental validation. Suggested next session MORINGA-PEPBD-20261016-EXPERIMENTAL-VALIDATION.

## Latest update — PEPBD-LITERATURE-CHECK-01, 2026-10-16

Objective: user asked to find published plastic-binding proteins/peptides and test
the existing network. Frozen protocol/panel before inference,13 core sequences plus
130 unlabelled composition-matched shuffles; fixed capacity16 three-seed ESM mean
heads, no training, no C0 or threshold selection. See
docs/product/PEPBD_LITERATURE_CHALLENGE_{PROTOCOL,RESULTS}.md and
outputs/pepbd_literature_challenge/run01/. Six full-text XML sources and2UniProt
FASTA retained under data/customer_sources/literature_challenge_20261016/.
Verified/scientific evidence: five predeclared directions match in all three seeds:
PPBP>PEBP on PP in saline; LCI-Y29R/G35R/KR2>WT PP retention; L4H>WT PS coverage.
Four comparisons share LCI; only three studies, not5independent tests or100%accuracy.
Known positives do not uniformly outrank shuffles; no real sequence negatives or
calibrated positive threshold. Constructs/conditions are mismatched and most cores
are out of the12mer/noC/noP task domain. No task-head exact sequence overlap;
ESM pretraining novelty not audited. No real adsorption utility gate passed.
Unknown: TA2-M1/M2 and three-repeat/chemical-label constructs not fully resolved;
supplement PDF inaccessible/archive timeout, so four-peptide KD ranking excluded.
Post-hoc frozen composition8 baseline tied all5comparisons; C/P zero-variance
standardisation produces extreme inputs, consistent with saturation. This is NOT
a fair ESM superiority comparison. Read baseline_interpretation.json alongside
posthoc_composition.json. No old scaler or model was changed to rescue the result.
Verification: all3heads/143queries/4materials replay exactly;4ESM re-encodings
maxerror2.09e-6; sources/checkpoints/shuffles/directions verified;329historical
files unchanged. External runtime: local CPU completed, no remote jobs/upload/delete;
successor must reverify all runtimes/hashes. Worktree: all prior modifications kept,
added literature tools/docs/data/outputs. Next: matched measured positive/weak-binding
panel and valid baseline before claiming screening utility. Do NOT tune on these
known cases, count shuffles as experimental negatives, or claim blind validation.
Recommended next session: MORINGA-PEPBD-20261016-EXPERIMENTAL-VALIDATION.

## Latest update — PEPBD-MATERIAL-CAPACITY-01, 2026-10-16

Objective: user authorised local comparison of material embedding dimensions4/8/16.
Frozen decisions: ESM mean absolute model, old train773/val140 only, all3seeds per
dimension, equal-material ensemble validation Huber selection, tolerance0.0001 then
smaller dimension. Old test187 excluded entirely; no C0 scoring, delta or global encoder.
Protocol/results: docs/product/PEPBD_MATERIAL_CAPACITY_{PROTOCOL,RESULTS}.md;
config/pepbd_material_capacity_v1.json; outputs/pepbd_material_capacity/run01/.
Verified state: nine task heads trained and checkpoint predictions replayed. Validation
Huber for4/8/16=0.25407/0.26907/0.24995; provisionally selected16. Validation MAE=
0.58827/0.59837/0.58357. This is exploratory reused-validation selection, NOT new
independent generalisation evidence. PS alone does not favour16. No real adsorption
or material-identity ablation validation. No post-result retries.
External runtime: local CPU D:/moringa-venv/Scripts/python.exe, all fits completed,
no remote processes/upload/deletion. Successor must reverify runtime and hashes.
Worktree: prior uncommitted state retained; added capacity config/tool/test/docs/results.
Next actions: fresh isolated-data verification and material-identity ablation under a
new protocol before scaling. Do NOT reuse old test to select dimensions or force C0.
Recommended new session: MORINGA-PEPBD-20261016-SCALE-DECISION at scale/server phase.

## Current handover — PEPBD-DELTA-PILOT-01, 2026-10-16

### Objective

User authorised necessary PepBD audit and a small local pilot of sequence replacement
learning, before later server/data migration and expansion. Long-term goal remains
sequence-only customer input, common materials and meaningful learned features.

### Frozen decisions

Protocol `docs/product/PEPBD_DELTA_PILOT_PROTOCOL.md`, config
`config/pepbd_delta_pilot_v1.json`, fixed run `outputs/pepbd_delta_pilot/run01/`.
Four simulation materials PE/PP/PS/PET; median recorded scores; observed-range-separated
single substitutions; global Hamming<=2 component split; fixed 3 seeds; four models;
validation-only checkpoint selection. No C0 scoring, structure prediction or CPEP
network replication. No test-driven additional training in run01.

### Verified state / Scientific evidence

All four local workbooks scanned: 2,322,985 valid rows. Pilot 1,100 records /447 robust
pairs /384 sequence components. Train/val/test records=773/140/187; pairs=313/54/80.
Real ESM token encoding completed; 12 task checkpoints trained. Direction accuracy:
composition 73.70%, ESM mean 78.62%, ESM global 63.35%, global+delta69.36%.
Delta gain +6.01pp,95%CI[-2.47,+15.56]pp, preregistered gate NOT PASSED. Global module
unsupported. See results document and original JSON. Independent checkpoint, encoder,
scaling, split and metric replay PASS; 777 software tests pass;329 protected files unchanged.

### Unknown / contaminated state

Simulation targets are not measured affinity. Multiple scores/sequence reflect untracked
conformations/trajectories; median is a recorded-score proxy. No causal mutation,
whole-protein, particle or customer validation. No C/P in source12mers; C0 remains a
known-positive experimental case, not a future blind test. Audit summary-field naming
erratum is in audit_errata.json and does not affect selection or training.
Initial encoder metadata set-serialization failure was corrected before fitting;
completed feature tensor and original source snapshot retained, no encoding or fitting
repeated. No host/tool crash occurred.

### External runtime state — successor must reverify

All pilot processes completed; no background model or remote process launched. Used
`D:/moringa-venv/Scripts/python.exe` CPU PyTorch and existing offline ESM35M cache.
No CUDA installation or server configured. Old UI runtime is not reverified. Recheck
executable, dependencies, caches, hashes and process ownership before any new run.

### Worktree state

Actual repo `C:\Users\董伯言\Desktop\AI moringa`, main HEAD
`81634e8479558281815554e804b85115612a35ef`. Uncommitted prior refactor, old SEQ-PS-01,
and new PepBD tools/config/model/tests/reports/outputs. No push/merge/deploy. User's
pre-existing B3 drive_status.json modification preserved. Do not delete untracked artifacts.

### Next actions

1. Review whether to run a new, preregistered ESM-mean absolute vs mean+delta trial,
   with fresh isolated holdouts and larger sample size. Current delta test was on
   the global encoder; do not assume transfer to the mean architecture.
2. For migration, inventory data/raw has70 files/1,936,133,490bytes. Four PepBD source
   files have recorded hashes; others still require checksums before transfer/removal.
   Plan storage for future embeddings, which can exceed24GB even in FP16 at full scale.
3. Ask user for server access only after agreeing a concrete workload and paths.
   Upload, verify remote hashes and readback/restore, then separately approve exact
   local deletion paths. No current migration or deletion has occurred.

### Do NOT

Do not rescue frozen run01 with changed hyperparameters or old test reuse, claim
significant delta gains, deploy simulation scores as adsorption probabilities,
force C0 positive, delete local data based only on upload completion, or reopen
Gate P/P2, PM-1, B3 or the previous SEQ-PS-01 run.

### Recommended next session

`MORINGA-PEPBD-20261016-SCALE-DECISION`. This completed local pilot is a phase boundary;
use repo manifests and this handover for subsequent scaling/server work.

## Current handover — 2026-10-16, SEQ-PS-01

### Objective

Sequence-only input, genuine learned representations, eventually common microplastic
recommendations. User permits a single material initially if adequate common-material
data are absent. User confirmed C0HKC5 adsorption on 1um PS; Py-GC/MS was mentioned,
raw records not inspected. Do not require extensive customer input fields.

### Frozen decisions

`config/sequence_ps_v1.json` and `docs/product/SEQ_PS_01_PROTOCOL.md`: real frozen ESM-2
35M + small neural head; PSBinder proxy labels only; 3 fixed seeds; validation-only
checkpoint selection; fixed 0.5 threshold; source/sequence exclusions and fixed split.
Known-positive C0 challenge is retrospective, not blind. No further run01 tuning.

### Verified state / Scientific evidence

205 retained records after 3 C0-near exclusions; train/val/test=143/30/32. ESM encoded
206 sequences; 9 task heads trained across main/baseline/control. Test AUROC main
0.6445 [0.4492,0.8242], composition 0.7461. Both preregistered scientific gates failed.
C0 candidate ensemble proxy score 0.003537 (<0.5), no positive tendency. Does not
contradict user wet evidence. Independent checkpoint replay PASS; 773 software tests
pass; 329 protected historical files unchanged. See `SEQ_PS_01_RESULTS.md` and
`outputs/sequence_ps_v1/run01/` for hashes, frozen sources, weights and actual results.

### Unknown / contaminated state

PSBinder weak negatives and plate/short-peptide target differ from whole-protein
particle adsorption. C0 query is 104 aa vs training 7–38 aa; actual construct identity
not reconfirmed. Foundation-model pretraining overlap unknown. No particle or common
material validation. Do not count a low domain-extrapolation proxy score as measured
nonbinding. Source compilation IDs do not permit independent phage-library holdouts.

### External runtime state — successor must reverify

All SEQ-PS-01 encoding, fit and challenge processes completed; no background model
training or remote process launched. `D:/moringa-venv/Scripts/python.exe` verified
torch 2.14.0+cpu, transformers 5.17.0. Existing offline ESM 35M cache used. GPU is an
RTX 4060 Laptop 8GB but this PyTorch environment has no CUDA; no installation made.
Old preview runtime not audited. Successor must reverify executables, caches and
processes; no process termination by name.

### Worktree state

Actual repo `C:\Users\董伯言\Desktop\AI moringa`, main at
`81634e8479558281815554e804b85115612a35ef`. Prior refactor plus new protocol, tools,
sequence head, tests and run artifacts are uncommitted; no push/merge/deploy. Original
user B3 drive_status modification remains protected. Do not delete untracked run01.

### Next actions / Do NOT

Freeze this negative branch. Before a new model branch, audit appropriate full-protein
and particle supervision, with a new independent held-out test. Do not rescue run01
by changing threshold, seeds or architecture until C0 is positive. Do not call C0
blind again after repeated observation. Do not substitute corona/simulation labels
for real particle adsorption. Do not restart Gate P/P2, PM-1 or B3.

### Recommended new session

`MORINGA-DATA-20261016-PARTICLE-SUPERVISION`. A new data/task phase warrants a fresh
session using these repo records. No tool crash/incident retirement was required.

## Priority supersession — 2026-10-10

The user explicitly requires deep learning in actual prediction and verified real
customer utility; frontend work is secondary. The 2026-10-08 snapshot below remains
an engineering baseline, not completion of the requested backend. Read
`docs/product/BACKEND_CAPABILITY.md` and the updated scientific requirement.
Audit confirms current customer recommendations use composition rules and no neural
checkpoint; original/reversed examples have identical features and PE/PS shortlists.
Customer predictive validity is not established. Next gate: label coverage and
learned-backend feasibility, then an actual model and independent customer evaluation.
No training or external runtime was launched in the 2026-10-10 audit; the old preview
session below was not reverified and must not be assumed active.
Recommended successor: `MORINGA-BACKEND-20261010-FEASIBILITY`.

## Objective

Serve the customer's decision: actual protein sequence + simple environment and particle information -> which material combinations to test first within their budget and availability. Public data discovery and implementation are authorised; ask for a server only for a concrete workload that needs one.

## Frozen decisions

- Active product code: `src/psbinder/product/`; default dispatch is customer-oriented. Historical commands remain accessible on demand.
- Distinguish scientific support from customer scheduling. Cost only resolves scheduling within a support group; permit ties and missing-information responses.
- No guessed charge for an unmodified particle, no fabricated probabilities or adsorption/removal quantities, no substitution of corona/simulation outcomes for direct adsorption.
- Sequence names/accessions do not prove experimental construct identity. Demo query_001 is a candidate, not a verified full-length C0HKC5 construct.
- Rules and validation gates are in `SCIENTIFIC_SPEC.md`. No reopening Gate P/P2, PM-1 or B3 in this refactor.

## Verified state

Functional local dashboard, loopback HTTP API, CLI, packaged seven-polymer catalog, evidence matching, availability/cost/budget scheduling and report exports implemented. Full suite **770 passed**; **329 protected historical files unchanged**. Isolated wheel executes the customer flow without NumPy. Browser input, shortlist, budget, costs and JSON export checked. See `docs/product/VERIFICATION.md` for commands, hashes and boundaries.

## Scientific evidence

Three primary sources registered. One reviewed qualitative lysozyme/2 μm sulfate PS adsorption record packaged, with reference-sequence provenance and missing conditions retained. Official CC BY article XML archived with hash. No direct C0HKC5 panel evidence curated. Existing datasets were assessed and excluded from default direct-adsorption labels where their endpoints or material geometry differ. See `docs/product/DATA_AUDIT.md`.

Historical Gate P/P2 is INCONCLUSIVE/CLOSED/PARK; PM-1 executed and FAIL; B3 contact stopped. These do not validate this customer tool. User wet experiments may exist outside the repo; missing local records must not be called unperformed experiments.

## Unknown / contaminated state

Composition rules are unvalidated. No prospective multi-protein/multi-material panel or calibrated outcome model exists. No sequence-homology holdout implementation yet; descriptive evaluation withholds only exact sequence and same study. Historical double-log/key-overwrite/prose issues are documented in `docs/product/MIGRATION.md`, preserved and excluded from product labels. No numeric outcomes inferred from figures. No synthetic example is actual experimental evidence.

## External runtime state — successor must reverify

Local preview URL `http://127.0.0.1:8765`; launched in this session with exec session ID `4083`, command `python -B -c "import sys;sys.path.insert(0,'src');from psbinder.dispatch import main;raise SystemExit(main(['serve','--port','8765']))"`, working directory below. This ID is session-scoped and is not a persistent PID. Restart with `./run_customer.ps1` if absent. Verify health, exact executable/command and port ownership before stopping or replacing any process. No remote server, training process or submission launched. Browser JSON download remains in Downloads; project copy is under outputs/customer_demo.

## Worktree state

Actual repo is `C:\Users\董伯言\Desktop\AI moringa`; similarly named `AI molinga` is not the audited repo. Branch `main`, HEAD `81634e8479558281815554e804b85115612a35ef`. Refactor changes are uncommitted; no push, merge or deployment. Pre-existing modification `outputs/stage1f/b3/submissions/drive_status.json` preserved. Historical snapshot includes its initial working contents. Generated build and wheel directories are ignored. Do not discard untracked customer source/data/docs as temporary files.

## Next actions

1. Review the customer workflow with an actual customer task: target endpoint, candidate materials, available budget and existing measurements. Keep the simple input flow; surface only missing fields that change the decision.
2. Curate additional reviewed, construct-resolved direct-adsorption observations with sources and material/condition provenance; never silently promote background datasets.
3. Freeze a prospective multi-protein/multi-material panel, measurement threshold and controls before seeing outcomes. Compare useful hits at fixed budget with material-only ordering, simple features and random expectations. Implement homology holdouts before claiming generalisation.
4. Use `tools/customer_evaluate.py` only with actual complete panel outcomes. It does not automatically pass a scientific release gate.
5. Reverify git, snapshots and external runtime in the next session. Request a server only if an identified data/model workload exceeds local capacity.

## Do NOT

Do not claim validated universal adsorption prediction, restart frozen branches, train on proxy labels, treat an unknown as negative, infer no wet work from repo absence, overwrite historical results, terminate processes by name, or claim the UI/tests establish scientific accuracy.

## Recommended next session

`MORINGA-PRODUCT-20261008-VALIDATION`. This refactor creates a new product phase, so continue customer acceptance and scientific validation in a fresh session using this handover and repo contracts as the source of truth. No incident/crash retirement was required during this turn.
