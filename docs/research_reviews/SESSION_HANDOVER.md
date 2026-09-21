# Session handover — apparatus → Stage 1 → 1D → 1E → 1F-A → 1F-A2 (B3 via the DTU service)

```
session retired   MORINGA-STAGE1F-A2-20260921-OUASSIL-91D-COMPLETION
next session      MORINGA-STAGE1F-B-<date>-PROBE-COMPARISON  (needs B3 ready first)
written           2026-09-21
```

Read `docs/STAGE1F_A_BASELINES.md` first — it is the reference for the baseline ladder. Then
`docs/STAGE1E_LOW_MODE_SENSITIVITY.md`, `docs/STAGE1D_SPECIES_DIAGNOSTIC.md` and
`docs/STAGE1_RESULTS.md` for how the trunk got here. The apparatus documents
(`docs/STAGE0_6_HOMOLOGY_FIREWALL.md`, `docs/STAGE0_5_PROTOCOL_FREEZE.md`,
`docs/STAGE0_VERIFICATION.md`) are still the reference for how the instrument was built and
frozen. This file records only what a successor must know that those documents do not.

## 0. The one thing that matters

**Stage 1F-A2 built the whole B3 pipeline. The three NetSurfP-2.0 submissions are the only
thing outstanding, and they are waiting on an undocumented service rate limit.**

```
B1 AAC20      (271, 20)   fingerprint 0000961d9d142f982f2412e7   VERIFIED
B2 Classic29  (271, 29)   fingerprint dc8646e0df3d610786fa1ef0   VERIFIED
B3 Literature (271, 91)   pipeline complete, NO DATA YET          WAITING ON THE SERVICE
B4 ESM480     (271, 480)  fingerprint 7291b0b8f8b44ddb93b53a0a   MATCHES STAGE 1
```

**A process was started to finish this.** It retries submission every 15 minutes and polls
every 5, writing its state to `outputs/stage1f/b3/submissions/drive_status.json`. **Do not
assume it is still running — check that file and the process list.** The command is:

```powershell
python tools/stage1f_b3_submit.py --drive --budget-minutes 1440 `
    --submit-interval-seconds 900 --poll-interval-seconds 300
```

It is idempotent and resumes from `jobs.json`, so restarting it is always safe; a longer or
shorter `--budget-minutes` only changes when it gives up. Each refused attempt is archived as
a numbered `submit_response_NN.json`, so the limit's behaviour over time is recorded.

**The blocker.** The DTU service answers `HTTP 200` with `Service submission limit reached`
once a window's allowance is spent, and sends no `Retry-After`. Eight jobs were consumed while
establishing the transport, so the three real batches have not been accepted yet. The window is
**longer than 1 h 30 m**: refusals at 02:30, 02:41, 02:46, 03:01, 03:16, 03:31, 03:46 and 04:01
UTC on 2026-09-21, thirteen attempts in total. The first submission was 02:12 UTC, so the
allowance may free up around 02:12 UTC the next day. Every refusal is archived as a numbered
`submit_response_NN.json`, and the payload hash recorded in each one matches the frozen plan,
so the refusals are the service's and not a malformed request.

**To resume, just run the driver.** Nothing else is needed: `jobs.json` holds zero valid
submissions, so `--drive` starts clean, and the assembly, verification, ladder report and
frozen config updates all run themselves once the records land:

```powershell
python tools/stage1f_b3_submit.py --drive --budget-minutes 1440 `
    --submit-interval-seconds 900 --poll-interval-seconds 300
python tools/stage1f_b3_assemble.py          # writes the 271x91 matrix and its report
python tools/stage1f_baselines.py            # folds B3 into the ladder report automatically
python -m pytest -q
```

`tools/stage1f_b3_submit.py` validates the payload locally before every POST and refuses to
spend a slot on anything the service would reject (empty lines, a header that is not a bare
token, a non-amino-acid character, a count mismatch). Submission slots are the scarce
resource here; do not remove that guard.

**The service protocol, learned the hard way** — do not repeat the two failures:

| transport | result |
|---|---|
| `pastefile` as a plain form field | job created, then failed: `No input sequences` |
| `pastefile` as a file part | job ran on the **filename** as the sequence (`seq: "SYNTHFASTA"`) |
| **`uploadfile` as a file part** | **works** — correct `n_seqs` and per-residue output |

Results: `/services/NetSurfP-2.0/tmp/<jobid>/summary.json` and
`.../tmp/<jobid>/<index>_<header>/<index>_<header>.json`. Status lives in the HTML comment
`<!-- jobid: <ID> status: <state> -->`; the rendered `Status:` text is wrapped in a `<span>`
and cannot be matched literally.

**10 sequences still use HHblits**, despite the page saying "fewer than 10 sequences uses
HHblits". The three real batches are 91/90/90, far above the boundary. Check
`summary.json["method"]` for each batch when the results arrive and record what it says.

**One open decision for the PI.** `asa_sum_normalized = asa_sum / Mass` needs UniProt's integer
mass. 248 of 271 accessions have a published value. **23 are demerged entries** — UniProt
reports `entryType: Inactive` with no sequence and no mass, and UniParc reports
`hasActiveCrossRef: false` for all 23, so the published value does not exist. Recomputing it is
not exact: against the 236 known pairs BioPython's molecular weight reproduces 94 exactly, with
a median offset of −0.64 Da and a worst relative error of 7.7e-3 (the three X-carrying
sequences). **No value has been invented for the 23.** Options: ratify a documented
recomputation for those rows, drop the feature, or re-freeze the 91 without it.

## 0b. How the trunk got here (Stage 1 → 1D → 1E)

**Stage 1E re-scoped the amine result.** The Stage 1D headline (+0.5116 bovine-only) is
substantially carried by proteins whose low-mode pattern is imbalanced between the two surface
states, so it is partly an ordering of which proteins come and go rather than of a graded
response. A smaller signal survives among reliably measured proteins.

```
Stage 1   amine      weighted aggregate +0.3104, null 95th 0.0840, p = 0.00498 (p_adj 0.00995)
Stage 1   carboxyl   weighted aggregate +0.0037, null 95th 0.1038, p = 0.483   -> NULL
Stage 1D  bovine-only +0.5116, 5/5 folds positive; species-only baseline -0.0717, eta^2 0.0003
Stage 1E  clean subset (all 6 relevant cells above low mode) +0.2929, but at the 0.0th
          percentile of same-size random draws
```

The decisive decomposition, folds held fixed to the full bovine-only partition:

| subset | n | sd Δ | aggregate ρ | null 95th |
|---|---|---|---|---|
| balanced (d = 0) | 139 | 2.638 | **+0.1832** | 0.1463 |
| imbalanced (d ≠ 0) | 61 | 6.883 | **+0.4656** | 0.2128 |
| all bovine | 200 | 4.428 | **+0.5116** | 0.1253 |

Performance tracks the target's spread, and the selection is not innocent: C0 is a **strict
subset** of the balanced group (124 of 139 — all-six-above implies `d = 0` but not the
converse), and both have a far narrower target than the whole set (sd 2.788 and 2.638 against
4.428). All 200 same-size random subsets have a target sd of 3.96 or more, so C0 sits at the
0.0th percentile on dispersion as well as on ρ. "Removing the low-mode cells" therefore selects
on the target's spread rather than on measurement quality — which is why no mandate category
(A/B/C) fits and the verdict is **D**.

**An earlier version of that report said C0 *is* the balanced group.** It is not, and the
contradiction is recorded in `docs/STAGE1E_LOW_MODE_SENSITIVITY.md` §6 rather than quietly
fixed. The tool's narrative is now generated from the computed composition.

Raw results: `docs/STAGE1_RESULTS.md`, `docs/STAGE1D_SPECIES_DIAGNOSTIC.md`,
`docs/STAGE1E_LOW_MODE_SENSITIVITY.md`.

**Still live, in priority order:**

1. **How much of the imbalanced proteins' Δ is imputed.** The mask does not exist, so this
   cannot be measured — only bounded by a dataset that publishes one.
2. **Whether the balanced-protein signal (+0.1832, above its own null) is itself solid.**
   It is the part that resists the low-mode explanation and is now the more interesting number.
3. **Calibrated magnitude.** Untested and parked.
4. Everything else — material/LESA, mechanism, analog, human transfer — parked.

**No next step has been chosen.** Stage 1E was a diagnostic; no architecture, backbone,
mechanistic feature, material descriptor or analog layer was introduced, and the low-mode
threshold was not adjusted or scanned.

## 1. Verified state

**All seven gates PASS after Stage 0.5**, which fixed the endpoint-vocabulary defect that
made gate D fail. **467 tests pass** (the figure has grown with each stage; pytest is the
collection method). The machine-readable record is
`outputs/stage0/report.json`; the raw console is `outputs/stage0/run_console.txt`.

| gate | status | one-line |
|---|---|---|
| E environment | PASS | `python` (`D:\Anaconda3`, 3.11.13) runs everything; `D:\moringa-venv` runs the encoder only |
| T test suite | PASS | pytest executes 467/467; `unittest discover` executes a subset |
| D data + labels | **PASS** | 840 contrast rows reproduce twice; endpoint+estimand ontology enforced; sign frozen |
| S split | PASS | 280 proteins → 253 units; order-independent; no unit straddles a fold |
| P representation | PASS | 280 × 480, finite, bit-reproducible from a cold cache |
| B baseline | PASS | bit-identical reruns; folds an exact partition; control correctly undefined |
| L controls | PASS | permutation null matches theory; leakage positive control ρ = 1.000 |

**The gates are green and the project is still blocked.** The gate suite verifies the
apparatus; it does not verify that the split delivers the homology separation it declares.
Stage 0.5's own audit found that it does not (§0). Green gates plus a blocking scientific
defect is the correct state to hand over.

One caveat on gate S: it certifies that clustering is deterministic and that no sequence
*unit* straddles a fold. It does not certify that the units were computed with the right
sensitivity. That is finding S1, and it is why S's PASS must not be read as "the split is
sound".

## 2. What changed in this session

Stage 0 (commit `c81b997`), 375 tests passing then:

* `src/psbinder/datasplits.py` — `sequence_clusters` is now order independent. It was a
  genuine reproducibility defect: greedy clustering followed caller order, so the same
  dataset produced different folds depending on arrival order. The memoised path sorted
  internally for its cache key, which hid the bug.
* `src/psbinder/esm_worker.py` — `DEFAULT_HF_HOME` and the generated worker path were
  relative to the working directory. Run from a subdirectory they resolve to an empty
  store and the encoder silently re-downloads a second checkpoint copy.

Stage 0.5 (commit `16b5cb3`), 432 tests passing:

* `src/psbinder/pscorona_identity.py` (new) — the protein-group identity policy.
* `src/psbinder/stage1_evaluation.py` (new) — within-fold ρ, pre-declared aggregation,
  permutation null, RMSE baseline, fold-stability reporting.
* `src/psbinder/registry.py` — `ESTIMANDS`, the `estimand` field, canonical
  `corona_enrichment`.
* `src/psbinder/analog.py` — `same_target` requires endpoint **and** estimand;
  `AnalogCase.target_match` is what admits a case.
* `src/psbinder/pscorona.py` — two-axis card, withdrawn imputation semantics,
  `registered_contrast_delta`, `low_mode_weight`, `all_replicates_above_low_mode`.
* `src/psbinder/datasplits.py` — `_cached_local_align` memoisation; `_length_guard_allows`
  extracted and made order-symmetric; both S1 defects documented in place.
* `tools/stage1_protocol.py` (new) — identity policy, label-blind feasibility audit,
  protocol definition, and the freeze gate.
* `tools/calibrate_sequence_prefilter.py` (new) — S1's measurements.

Stage 0.6 (the homology firewall replacement), 457 tests passing:

* `src/psbinder/homology_firewall.py` (new) — exact pairwise similarity via parasail,
  the similarity graph, connected components, fold assignment, the hard verification, and
  five regression controls.
* `tools/stage0_6_firewall.py` (new) — the runnable verification over the 271 proteins.
* `src/psbinder/datasplits.py` — the legacy path is documented as defective and barred from
  Stage 1; `_cached_local_align` memoisation kept.
* `tools/stage1_protocol.py` — binds Stage 1 to `homology_firewall` v`stage0.6` and refuses
  to freeze unless the firewall passes with no failed control and no spanning component.
* `pyproject.toml` — `homology = ["parasail>=1.3.4"]`.
* `config/stage1_protocol.json` — **written and frozen** (previously withheld).
* `tests/test_homology_firewall.py` (new) — 25 tests, including the S1 pair as a control.
* `docs/STAGE0_6_HOMOLOGY_FIREWALL.md` — the report.

Stage 1 (commit `a0e9edb`), then Stage 1D (commit `3d4b7c1`), then Stage 1E (the head):

* `tools/stage1_run.py` (new) — the frozen Stage 1 execution: read-only preflight, both
  contrasts reported separately, within-fold ρ, weight-pinned partition seeds, permutation
  null, no rescue path.
* `tools/stage1d_species_diagnostic.py` (new) — label/data audit, bovine-only subset with its
  own components and folds, species-only diagnostic baseline.
* `tools/stage1e_low_mode.py` (new) — the low-mode sensitivity diagnostic and its classifier.
* `tools/stage1e_balanced_only.py` (new) — the fixed-fold balanced/imbalanced decomposition
  that decides Stage 1E.
* `src/psbinder/pscorona.py` — `all_replicates_above_low_mode`, `low_mode_weight` and the
  documented `low_mode` vocabulary used by both diagnostics.
* `src/psbinder/stage1_evaluation.py` — `stability` reporting added for the partition audit.
* `tests/test_stage1d_species.py` (new, 10 tests) plus additions to `test_pscorona.py` and
  `test_calibration_and_data.py`.
* `docs/STAGE1_RESULTS.md`, `docs/STAGE1D_SPECIES_DIAGNOSTIC.md`,
  `docs/STAGE1E_LOW_MODE_SENSITIVITY.md` — the three reports.

Stage 1F-A (the current head), 560 tests passing:

* `src/psbinder/representations.py` (new) — B1 AAC20 and B2 Classic29, sequence-in and
  numbers-out, with the ambiguous-residue rule and the frozen feature order.
* `src/psbinder/fold_preprocessing.py` (new) — the frozen probe: train-fold-only scaling and
  the closed-form ridge head, plus the zero-variance drop rule and its equivalence proof.
* `src/psbinder/component_bootstrap.py` (new) — the paired homology-component bootstrap and
  the pre-frozen reading of `D`.
* `tools/stage1f_baselines.py` (new) — builds and verifies the ladder; calls no contrast loader.
* `tools/stage1f_b3_spec.py` (new) — recovers the published 91-feature specification from the
  authors' release and validates every feature it can recompute.
* `config/stage1f_protocol.json`, `config/stage1f_b3_specification.json` (new) — frozen.
* `tests/test_representations.py` (29), `tests/test_fold_preprocessing.py` (19),
  `tests/test_component_bootstrap.py` (26), `tests/test_stage1f_apparatus.py` (19).
* `docs/STAGE1F_A_BASELINES.md` — the report.
* `pyproject.toml` was **not** changed, but **BioPython 1.88 was installed into the suite
  interpreter** for B2. Recorded in the Stage 1F config; a test fails if the installed
  version drifts from the record.

Also added and committed:

* `tools/stage0_verify.py` — the gate harness. Runs are ~25 min (`S` dominates).
* `tools/stage0_stats.py` — prints the apparatus figures from `oof_predictions.json`.
* `tools/reconcile_imputation_stats.py` — reproduces the withdrawn imputation finding.
* `docs/STAGE0_VERIFICATION.md`, `docs/STAGE0_5_PROTOCOL_FREEZE.md`,
  `docs/PROCESS_HYGIENE.md` — the reports and the permanent process rule.
* `outputs/stage0/`, `outputs/stage1/` — the evidence artifacts.

`README.md` **has** been corrected to document pytest instead of `unittest discover`, with
the current test count.

`tools/audit_ps_corona.py` was examined and then **reverted to its committed state**. An
early hypothesis that it mismapped cell indices was wrong; its pooled and per-condition
figures are self-consistent with what it prints. Do not "fix" it again without new evidence.

## 3. Contaminated or superseded results

`outputs/stage0/` was overwritten several times during the session. Anything written
before the final run is superseded. Two earlier gate-B statistics were computed with a
**permuted index space** (two orderings of the same proteins were conflated) and are
meaningless; the numbers in `docs/STAGE0_VERIFICATION.md` come from the final run only.
If `report.json` and the document disagree, the document is wrong — regenerate it.

**Stage 1D's headline number is superseded in interpretation, not in value.** `+0.5116` is a
correct measurement of the bovine-only partition, but Stage 1E showed it is substantially
carried by the 61 proteins whose low-mode pattern is imbalanced between the two surface
states. Do not quote `+0.5116` as the size of the amine signal without the Stage 1E
decomposition beside it. `docs/STAGE1D_SPECIES_DIAGNOSTIC.md` still says what it said; read
`docs/STAGE1E_LOW_MODE_SENSITIVITY.md` for what it means.

**`docs/STAGE1D_SPECIES_DIAGNOSTIC.md` records the porcine/bovine low-mode percentages** that
Stage 1E reused. They were computed by Stage 1D's serum-only audit, which is committed and
re-runnable; Stage 1E did not recompute them.

**One tool was destroyed and rebuilt during Stage 1E.** `tools/stage1e_low_mode_sensitivity.py`
was truncated to 0 bytes by a self-referential PowerShell rewrite (`ReadAllText` argument
error, so `WriteAllText` received empty content) and is gone; it is replaced by
`tools/stage1e_low_mode.py`. Note that `ast.parse("")` succeeds, so a syntax check is not a
guard against this — file size is. The rule is recorded in `docs/PROCESS_HYGIENE.md`. No
Stage 1E number was lost: the rebuilt tool was re-run from scratch and
`outputs/stage1/stage1e_console.txt` is its raw console.

A long-running background job (`pwsh-33`) was started on stale code and had to be killed;
its Python children held a file lock on `run_console.txt` and were terminated by matching
process command lines. Two other jobs (`pwsh-28`, `pwsh-30`) completed on superseded code.
No process of *this* project should still be running — **verify rather than assume**:

```powershell
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like '*stage1e*' } | Select-Object ProcessId, CommandLine
```

Replace the pattern with whichever this project's entry point was; the point is to match on
the command line and then **read the path**, not to match on a stage name.

### This machine is shared with another project — do not kill broadly

While Stage 0 ran, a **different** project was training on the same machine:
`C:\Users\董伯言\Desktop\EMG-project-hla-emg`, running six processes
(`tools\run_stage0_v1.py --tag stage0v1-20260917`, seeds 0/1/2), plus later
`trunk_diag_normalization.py`, `trunk_overfit_sanity.py` and a `braindecode` environment
running `audit/phase3b/20_verify_phase3b.py`. None of those belong to this repository.

**Near-miss, recorded deliberately.** Cleaning up the stale verifier was done by killing
processes matching `*stage0_verify*`. That pattern is safe only by luck: the other
project's entry point is `run_stage0_v1.py`, so a looser pattern such as `*stage0*` would
have killed three live training runs in a project this session does not own. A blanket
`Stop-Process -Name python` would have done the same.

**Rules for the successor:** before killing any process, print the full command line and
confirm the executable path is inside this repository. Never kill by process name. On
Windows a killed wrapper can leave orphaned children holding file locks, so check for
children too. If a file lock blocks a write, identify the holder rather than deleting the
file.

**Consequence for runtimes.** The gates compete for CPU, so wall-clock is unstable:
`S` has been observed at 513 s, 1181 s and longer, and `T` at 210–669 s. Gate *results*
were identical across all of those runs; only the clock moved. Do not read a long runtime
as a hang, and do not tune a timeout to a single observation.

## 4. Repository state

Nine commits carry this work; the tree is clean at the Stage 1F-A commit.

| commit | content |
|---|---|
| `c81b997` | Stage 0 apparatus verification |
| `1b6eb93` | every gate re-run against that commit; identical results |
| `16b5cb3` | Stage 0.5 protocol freeze and the S1 defect |
| `4322cc5` | Stage 0.6 homology firewall replacement, Stage 1 config frozen |
| `a0e9edb` | alignment provenance recorded for the Stage 1 preflight |
| `02fccf5` | Stage 1 executed — amine signal, carboxyl null |
| `3d4b7c1` | Stage 1D — the amine signal is not a species artefact |
| `586c914` | Stage 1E — within-bovine low-mode sensitivity; verdict D |
| `f7c70e5` | Stage 1E correction — C0 is a subset of the balanced group |
| `4d5fa66` | Stage 1F-A — baseline ladder B1/B2/B4 verified, B3 recovered and blocked, protocol frozen |
| `61bc977` | Stage 1F-A — the shared protein ordering is checked, not asserted |
| `198558a` | Stage 1F-A2 — B3 pipeline built end to end; NetSurfP submission rate-limited |

The Stage 0 evidence is commit-pinned: all gates were run twice with identical outcomes,
checksums, embedding fingerprint and permutation figures, the second time with no source file
modified. `docs/STAGE0_VERIFICATION.md` §Provenance records the comparison.

**One dependency is new.** `parasail>=1.3.4` is required by `psbinder.homology_firewall` and
declared in the `homology` extra. It is installed in the suite interpreter (`D:\Anaconda3`).
Without it the firewall module cannot import and Stage 1 cannot run.

## 5. Decisions resolved, and what now blocks

All four decisions raised by Stage 0 were **settled by Stage 0.5** and are implemented and
tested. Do not reopen them:

1. **D1** — neither a distinct endpoint nor an alias. Two axes: `endpoint =
   corona_enrichment`, `estimand = surface_response_contrast`, and the strict analog gate
   requires both.
2. **D2** — the question was dissolved rather than answered. Cell-level imputation state is
   `unknown`; the low-mode indicator is a sensitivity diagnostic and must never filter the
   primary analysis.
3. **D3** — the per-condition table is superseded, not regenerated, because the semantics it
   was evidence for were withdrawn.
4. **D4** — multi-accession groups are excluded from Stage 1's primary set. 271 of 280 groups
   are eligible; every exclusion is recorded with its reason.
5. **Sign orientation** — frozen in `registered_contrast_delta` and asserted on all 840 rows.

**Finding S1 is resolved by Stage 0.6.** Nothing blocked Stage 1, and Stage 1 ran; Stage 1D
and Stage 1E then qualified its result rather than blocking it. **No blocker is open.** The
Stage 1E verdict D is a *finding*, not a defect: the diagnostic worked and returned an outcome
the mandate did not anticipate.

Decision status after Stage 1E:

* **KILL — carboxyl.** Stage 1 was designed to be able to kill either contrast, and it killed
  this one. p = 0.483, sign flips across partitions, 0/5 folds beat the mean baseline on RMSE.
  Do not rescue it; a rescue is a new hypothesis and needs its own freeze.
* **PROVISIONAL KEEP — amine rank signal.** Survives the 30% firewall, survives the species
  diagnostic. Stage 1E does not kill it but limits what it can be: the signal is concentrated
  in proteins whose low-mode pattern changes between states, and the part measured on reliably
  observed proteins is +0.1832 against its own null 95th of 0.1463 — above the null, but not
  comfortably.
* **PARKED — calibrated magnitude, generic corona, human transfer, mechanistic
  interpretation, Material/LESA, analog, fusion.** LESA stays frozen.

## 6. First concrete actions for the successor

Nothing is queued. The successor's first job is to choose the next question, and the choice is
the PI's, not the agent's. Stage 1E was a diagnostic; it did not change any endpoint, estimand,
split, label or metric.

If the successor wants to re-establish the ground before proposing anything, in order:

1. `python tools/stage0_6_firewall.py` (~4 s) — confirm `max_cross_fold_S_short < 0.30` and
   5/5 controls. Do not trust this document; trust a fresh run.
2. `python -m pytest -q` — confirm the suite is green.
3. `python tools/stage1_run.py --preflight-only` — confirm the config SHA256 still matches the
   frozen `config/stage1_protocol.json` and all 10 preflight checks still PASS. There is no
   `--dry-run`; the flag is `--preflight-only`.
4. Read the three Stage reports and `outputs/stage1/stage1e_balanced_decomposition.json`. The
   decomposition is the number that matters now, not the Stage 1D headline.

Three candidate directions, stated as questions rather than plans, because each changes what
is being studied and so each is a PI decision:

* **Q1 — is the balanced-protein signal real?** +0.1832 on 139 proteins with 4/5 folds positive
  and its own permutation null at 0.1463 is suggestive, not established. It needs a
  pre-registered test on a partition that did not produce the number, and it should be
  declared *before* it is run.
* **Q2 — can the imputation confound be bounded rather than assumed?** The mask does not exist
  in this deposit, so no amount of re-analysis inside this dataset settles it. It would need a
  corpus that publishes the pre-imputation mask, or an independent measurement.
* **Q3 — is anything about the *rank* claim worth building on?** Stage 1's own framing was
  "ranking information, not calibrated amplitude". If the trunk is to carry architecture, this
  is the claim it carries, and the successor should decide whether that is enough of a claim
  to justify one.

Do not start from a model. Stage 1D and 1E were both decided by a ridge regression on frozen
embeddings; nothing in either result says a larger model is the missing ingredient.

## 7. Traps worth knowing

* **Never kill a process by name.** `docs/PROCESS_HYGIENE.md` is a permanent rule. Another
  project on this machine runs `tools/run_stage0_v1.py` with live seeds; `*stage0*` would
  match it. Print the command line and path first.
* **`python` ≠ `py -3`.** `py -3` resolves to `D:\python\python.exe`, which has no pytest,
  no scipy and no parasail.
* **`parasail` is required for Stage 1** and lives in the `homology` extra
  (`pip install -e ".[homology]"`). It is installed in the suite interpreter.
* **`local_align` is still the slow pure-Python aligner** and is still used by
  `datasplits.sequence_clusters`. Do not use that path for Stage 1.
* **Do not read `pairwise_alignments.csv.gz` as JSON** — it is gzipped CSV, 36,585 rows.
* **Runtimes are load-dependent.** Gate `S` has been observed at 513 s and 2317 s with
  identical results. A long runtime is not a hang.
* **The Stage 0 apparatus figures are not evidence.** `Delta+ ~ +0.356`, `Delta- ~ +0.032`
  are EXPLORATORY and barred from every protocol choice. Stage 1 must use seeds that did not
  produce them.
* **Stage 1 is internal replication, not prospective pre-registration.** `n_permutations`
  (200) and the partition seed list were declared *after* the frozen config was found to omit
  them; they are hashed in `outputs/stage1/stage1_run_parameters.json` but they did not
  precede the numbers. Say so when the result is cited.
* **Never call a low-mode cell "imputed".** The pre-imputation mask does not exist in this
  deposit. The classifier is `log2 LFQ <= 21.0` and the word is `low_mode`. Any inference of
  the form "this observation was imputed" is unsupported, including inside Stage 1E.
* **Selecting on "clean" cells selects on target spread.** Stage 1E's decisive result: the
  all-6-cells-above-low-mode subset is *exactly* the group with balanced low-mode counts, and
  that group has a much smaller target sd (2.638 vs 6.883). Any future subsetting on
  measurement quality must report the resulting target dispersion, or it will read as a
  measurement effect when it is a dispersion effect.
* **Permutation p-values never reach 0.** `p = (b + 1) / (m + 1)`; with 200 draws the floor is
  0.00498 (0.00995 after the Bonferroni across the two contrasts).
* **Do not re-add a pooled-concatenation endpoint.** `tests/test_stage1_evaluation.py` asserts
  none exists, because a pooled ρ inverted the sign of `Delta+` relative to the within-fold
  average.
* **MMseqs2 is not available here** (no win-64 build; WSL cannot reach localhost). If it
  becomes available, re-running the same alignments is a ~4-second job.


