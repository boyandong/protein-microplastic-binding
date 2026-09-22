# Session handover — Gate P and Gate P2: Protein representation adequacy

```
session retired   PROTEIN-REPRESENTATION-GATE-P-20260921
next session      MORINGA-<PHASE>-<YYYYMMDD>-<PURPOSE>   (the choice of phase is the PI's)
written           2026-09-21
head              ed47107 (Gate P2) on a07c3ba (first handover)
```

Read `docs/STAGE1F_B2_GATE_P2.md` first — it is the governing report. Then
`docs/STAGE1F_B_GATE_P.md` (**superseded as a verdict; read its header first**), then
`docs/STAGE1F_A_BASELINES.md` (the ladder and the probe) and `docs/STAGE1F_A2_B3_SERVICE.md`
(why B3 is blocked, and the approved mass rule). This file records only what a successor must
know that those documents do not.

> ## TWO BRANCHES SHARE THIS FILE — read the branch header before the section number
>
> This handover was written by the Protein-representation session and then **appended to by a
> separate, parallel P×M session** whose addendum is at the end. The two branches ran under an
> information firewall and each is authoritative **only** for its own scope. Section numbers
> therefore restart at the addendum:
>
> | reading about | go to |
> |---|---|
> | Protein representation / Gate P / Gate P2 | **PART A** — `§A0` … `§A7` (this file, above the addendum) |
> | the P×M interaction branch | **PART B** — the `ADDENDUM` at the end of this file |
>
> **Neither branch's numbers may be used for the other's decisions.** A reader of PART B must
> also read the correction in the navigation block immediately below, because PART B's
> framing depends on a Gate P verdict that the PI has since revised.

> ## CORRECTION AFFECTING PART B — Gate P was NOT a FAIL
>
> The P×M addendum below was written while the fixed-alpha Gate P run stood at **FAIL**, and it
> reasons from the premise "*Gate P has now found that the frozen ESM-480 representation is
> adequate*" / "*is not adequate*". **That premise no longer holds.** The PI reviewed the
> fixed-alpha run and reclassified it:
>
> ```
> GATE P = INCONCLUSIVE — PROBE CONFOUNDED
> classification: B — experimental-design / diagnostic failure
>                 NOT C — ESM architecture failure
> ```
>
> and then the probe-fair rerun (Gate P2) returned **INCONCLUSIVE** on its own frozen rules.
>
> So the correct premise for any P×M reasoning is: **the adequacy of the frozen ESM-480 encoder
> is UNRESOLVED, not refuted.** PART B's *conclusions* — that a PM-1 PASS would be exploratory,
> that a PM-1 FAIL is not attributable to the encoder, and that the audit measurements are
> encoder-independent — remain sound and in fact depend less on Gate P than the text suggests.
> Only its statement of the premise is stale. **The addendum's own text has been left exactly
> as its author wrote it**; this note is the correction, placed here rather than inside someone
> else's section.

## PART A — Protein representation (Gate P / Gate P2): `PROTEIN-REPRESENTATION-GATE-P-20260921`

## A0. The one thing that matters

> ## GATE P IS CLOSED — PI FINAL REVIEW
>
> ```
> FINAL SCIENTIFIC VERDICT:  GATE P = INCONCLUSIVE       CLOSED
> RESEARCH TREE STATUS:      Protein representation adequacy = UNRESOLVED / PARK
> ```
>
> **Do not run Gate P3. Do not try another probe. Do not change the alpha grid, the scaler,
> the ESM layer, the pooling or the representation in order to obtain PASS. No further
> Protein-representation experiments are authorised at this stage.** Gate P and Gate P2 are
> archived unchanged; nothing in either is to be re-run, re-tuned or re-opened.
>
> **The allowed conclusion, and the only one:**
>
> > **"Frozen ESM480 contains real transferable Protein information, but its adequacy
> > relative to simple classical Protein representations remains unresolved."**
>
> **Do NOT write** that ESM is inadequate · that ESM is superior · that ESM is validated as
> the optimal P encoder. All three are unsupported and each has been explicitly withdrawn.
>
> **A successor session must not propose a Protein-representation experiment.** If one is
> proposed, it is a new scientific branch and requires a fresh PI decision — it is not a
> continuation of this one.
>
> **For PART B (the P×M branch):** ESM may continue only under its already predeclared
> conditional assumption — *"Conditional on frozen ESM being an adequate Protein
> representation…"* — which does **not** retroactively make Gate P PASS.

**Gate P2 = INCONCLUSIVE.** One clause of the frozen PASS rule fails and neither FAIL rule
fires. Every clause is an inequality against a constant frozen in the mandate, so there is
nothing to interpret:

```
                         20240917(prim)   20240918      20240919
B1 AAC20                    +0.3773        +0.3696       +0.3982
B2 Classic29                +0.3952        +0.3777       +0.3754
B4 ESM480                   +0.2744        +0.3960       +0.3681
B4 - B2            D = -0.1208,  95% percentile CI [-0.2605, +0.0120]

PASS A nested null  0.2744 > 0.1418    ✅      FAIL-R  primary CI upper < -0.05?  no  ✗
PASS B folds > 0    4/5                ✅      FAIL-S  aggregate <= null 95th?   no  ✗
PASS C stability>0  0.3960, 0.3681     ✅
PASS D CI low > -0.05   -0.2605        ❌   <- the only failing clause
PASS E stability D  +0.0183, -0.0073   ✅
```

**The primary partition shows ESM 0.12 behind Classic29; both stability partitions do not
reproduce it** — ESM is the *best* of the three arms on 20240918. That disagreement is why the
frozen rules return INCONCLUSIVE, and why no wording may convert it into FAIL.

**Two Gate P runs now exist and they answer different questions. Never mix their numbers.**

| | fixed-alpha Gate P | Gate P2 |
|---|---|---|
| probe | scaler → ridge(**alpha pinned at 1.0**) | scaler → ridge(alpha **selected** by inner CV) |
| B4 primary | +0.1859, FAIL recorded | +0.2744, INCONCLUSIVE |
| B4 folds beating the mean baseline | **0/15** | **13/15** |
| status | **superseded as a verdict; archived unchanged** | governing |

The PI's review of the first run stands and is quoted at the top of
`docs/STAGE1F_B_GATE_P.md`:

```
GATE P = INCONCLUSIVE — PROBE CONFOUNDED
classification: B — experimental-design / diagnostic failure
                NOT C — ESM architecture failure
```

Its FAIL is **withdrawn as a scientific conclusion**. **Do not write, anywhere, that this work
shows ESM is inadequate, that ESM is a bad encoder, or that the protein side carries no
signal.** None of those is supported by either run.

## A1. ESM's own signal is now established. Its adequacy is not.

This distinction is the easiest thing to lose, so it is stated on its own.

**Established.** The frozen ESM480 carries real, transferable, protein-dependent information
about the published processed amine-response ranking: primary aggregate +0.2744 against a
nested-pipeline permutation null whose 95th percentile is 0.1418, with **no permutation out of
200 reaching it** (empirical p at the 0.00498 resolution floor); positive on all five folds of
both stability partitions; best of the three arms on 20240918.

**Not established.** That it is adequately non-inferior to Classic29. The primary interval
[−0.2605, +0.0120] reaches below the −0.05 margin.

**Not resolvable by trying further probe variants.** Selecting a probe until the margin clears
is exactly the selection the discipline forbids. The honest routes are more data, or a
pre-registered test on partitions that produced neither number. Both are PI decisions.

**A Gate P2 verdict is never a licence to repair the model.** No new backbone, layer, pooling,
fine-tuning, projection, feature selection, probe variant or alpha-grid change without a PI
decision and a new freeze.

## A2. Verified state

| item | state |
|---|---|
| Gate P2 | **INCONCLUSIVE** (A, B, C, E hold; D fails; no FAIL rule fires) |
| Gate P (fixed alpha) | **superseded — PROBE CONFOUNDED**, archived unchanged |
| B1 / B2 / B4 | READY, fingerprint-matched before every run |
| B3 | **BLOCKED_EXTERNAL**, never submitted, in neither Gate P path |
| test suite | **718 passed** (`python -m pytest -q`) |
| commits | `902308b` + `b3ef49f` (Gate P), `a07c3ba` (first handover), `ed47107` (Gate P2) |

```powershell
python tools/stage1f_gate_p2.py --preflight   # apparatus only (~3 s)
python tools/stage1f_gate_p2.py               # the frozen run, ~32 min (the nested null dominates)
python tools/stage1f_gate_p.py                # the archived fixed-alpha run, for reference
python -m pytest -q
```

## A3. What is live now, in priority order

**Nothing in the Protein-representation branch.** It is CLOSED at INCONCLUSIVE, the Research
Tree status is UNRESOLVED / PARK, and no further experiments are authorised. The list below is
the measurement record of why it is parked; **it is not a work queue and it must not be read
as one.**

1. **The primary/stability disagreement.** Why is ESM 0.12 behind on 20240917 and
   level-or-ahead on the other two? **Recorded as an unknown, not as a task.** Investigating it
   would be a new design requiring a fresh PI decision and its own freeze.
2. **Whether to freeze the ESM encoder.** Closed: Gate P is CLOSED at INCONCLUSIVE, so it is
   not frozen on the strength of this work. The P×M branch continues only under its
   predeclared conditional assumption.
3. **The selected penalisation is not sharply identified.** Most folds chose alpha 100–10,000,
   but three landed at the grid extremes (B4's fold 4 chose 0.01; B2 on 20240919 chose
   0.0032). The inner criterion is flat or noisy at this sample size. Recorded as an
   observation — **no clause of either verdict references alpha stability, it must not be
   recruited into one, and the grid must not be changed to sharpen it.**
4. **B3** remains `BLOCKED_EXTERNAL` and **is not pursued further on the main line.**
5. **Stage 1E is untouched.** The amine result remains entangled with the published matrix's
   low-mode / missing-value structure. Nothing here is a claim about biological mechanism.

## A4. Do not let the two runs' numbers drift together

Fixed-alpha B4 = 0.1859 and nested B4 = 0.2744 are measurements of **the same matrix through
different probes**, not two estimates of one quantity. Likewise the two permutation nulls are
not comparable: the first used the fixed-alpha pipeline, the second reruns the full nested
selection including a fresh alpha choice on every draw.

## A5. B3 = BLOCKED_EXTERNAL, and the service is closed

The PI stopped all NetSurfP-2.0 contact: no retry, no batch change, no endpoint change, no
NetSurfP-3.0, no substitute predictor. **Do not run `tools/stage1f_b3_submit.py --drive`
without a fresh PI instruction.**

Eighteen refusals are archived. The 24-hour-reset hypothesis from the previous session is
**falsified**: a refusal was still served at 05:01 UTC and again at 06:07 UTC, three hours
after the last accepted job. B3 has never been submitted successfully and has zero of its 55
NetSurfP features.

If the service ever recovers, B3 may be added as a **strengthening test only** — it may not
change the Stage 1F-B protocol, its metrics, or any parameter chosen from the Gate P result.

> **Superseded by the PI's final review:** B3 is **not pursued further on the main line**, and
> no further Protein-representation experiments are authorised. The sentence above is retained
> as the pre-closure rule it was; it is not an invitation to re-open B3.

**The archival mass route was attempted and closed for a measured cost reason.** Archived
UniProt releases exist back to 2010, but the per-taxonomy divisions that would make a targeted
lookup affordable exist only for the current release, so recovering 23 integers means ≥24 GB
per candidate archived release. UniParc has no mass field; the REST API has no historical
endpoint. Two things were learned anyway and are recorded in `docs/STAGE1F_A2_B3_SERVICE.md`
§6b: UniProt's integer mass is `round(sum(CRC four-decimal average residue masses) + 18.0152)`
(220/235 exact, median residual +0.09 Da), and for the 20 demerged accessions whose length
matches the paper's own search database that formula agrees with the paper's published
molecular weight to ≤1 Da on 25/30. The PI has approved that bounded reconstruction with
`mass_source = crc4dp_sequence_reconstruction_approximation` and a three-variant sensitivity
(nominal / −1 / +1 Da) for any future B3 run. **No mass was written into the pipeline.**

## A6. A correction to the previous handover's protein-sequence record

The previous handover said three accessions (`A0A286ZKG9`, `A0A287AYH9`, `I3LHI7`) carry a
**different** sequence from ours. A fresh authoritative query in this session found **no such
accession**: of 271, **235 have a live UniProt entry whose sequence is byte-identical to the
frozen one**, 26 are `inactive:DELETED`, 9 are `inactive:MERGED`, and 1 has no record. The
"different sequence" note described the length of a sequence under a *secondary* accession,
not a frozen sequence that disagrees. `uniprot_mass.json`'s own `sequence_check` block agrees:
236 `identical`, 0 `differs`.

What is real: 35 accessions have no sequence in their current entry. For each, a UniParc entry
whose sequence is byte-identical to ours exists, and for 29 of the 35 the frozen length matches
the paper's own MaxQuant database. **Six do not** — `A0A3Q1MFR4`, `F1MER7`, `F1MKS5`, `F1SHM0`,
`I3LHI7`, `I3LTW0` — and the paper's molecular weights belong to the *other* sequence. Those six
must not have a paper MW attached to them. Record:
`outputs/stage1f/b3/diag_sequence_uniprot.json` (diagnostic only).

## A2b. Verified state (superseded list, kept for the record)

| item | state |
|---|---|
| Gate P | **FAIL** (see the §0 qualification) |
| B1 / B2 / B4 | READY, rebuilt and fingerprint-matched before the run |
| B3 | **BLOCKED_EXTERNAL**, never submitted, not in the Gate P path |
| test suite | **671 passed** in 149.6 s (`python -m pytest -q`) |
| protocol hashes | both verified before the run and recorded in the artifact |
| commit `902308b` | `tools/stage1f_gate_p.py`, `docs/STAGE1F_B_GATE_P.md`, STOP record |
| commit `b3ef49f` | `gate_p_results.json`, console, sequence diagnostic, refusal 18 |

Reproduce the whole result:

```powershell
python tools/stage1f_gate_p.py --preflight   # apparatus only, no experiment (~3 s)
python tools/stage1f_gate_p.py               # the frozen run (~1 min)
python -m pytest -q
```

## A7. Two defects this session found in its own harness

Both were caught by the preflight **before** any measurement was taken, and both are fixed
rather than worked around. Recorded because a successor will read the tool.

1. **The cross-fold firewall check was the wrong test.** It measured the maximum S_short over
   all 36,585 pairs and reported 0.9958, which would have read as a firewall violation. Two
   proteins *inside one component* are expected to be highly similar; the invariant is about
   pairs in *different* folds. It now measures exactly that — 0.2530 / 0.2929 / 0.2530, all
   below 0.30 — and counts offending pairs rather than all cross-fold pairs.
2. **The bootstrap comparison key did not match the key the verdict looked up**, raising a
   `KeyError` after the bootstrap had already run. Harmless, but it wasted a full run.

Both are the reason the tool has a `--preflight` mode that runs no experiment. Use it.

## A8. What is live now (superseded list, kept for the record)

1. **The verdict label.** FAIL or INCONCLUSIVE depends on §6.1 of the report's definition of
   *weak*. This is a PI decision and it is the only thing between this session and a settled
   Gate P.
2. **Whether to freeze the ESM encoder.** On the measurements: no. Both readings agree that the
   frozen ESM is not *demonstrated* adequate and is *demonstrated* worse than a 29-feature
   baseline. Freezing it needs a PI decision that the verdict does not supply.
3. **The probe.** The largest lever on the result is not the representation — unscaled, the
   arms are indistinguishable. Whether a scaled probe is the right instrument for a
   480-dimensional representation is a scientific question. **This session did not touch the
   probe and must not be read as proposing a change to it.**
4. **B3**, if the service ever recovers: strengthening test only.
5. **Stage 1E is untouched.** The amine result remains entangled with the published matrix's
   low-mode / missing-value structure. Nothing here changes that, and nothing here is a claim
   about biological adsorption mechanism.

> **All five items above are SUPERSEDED by the PI's final review** (see the block at the top
> of §A0). Gate P is CLOSED at INCONCLUSIVE, the Research Tree status is UNRESOLVED / PARK,
> and no further Protein-representation experiments are authorised — including another probe,
> a changed alpha grid, a different scaler, and any change to the ESM layer, pooling or
> representation in order to obtain PASS.

## A9. Repository state

Six commits carry the Protein-representation session, in order:

| commit | content |
|---|---|
| `902308b` | Gate P harness, report, B3 STOP record |
| `b3ef49f` | Gate P artifacts, refusal 18 |
| `a07c3ba` | first handover |
| `ed47107` | Gate P2 harness, report, artifacts |
| `d0dc29d` | handover PART A / PART B split and the PART B premise correction |
| `9d550fd` | **Gate P CLOSED** — the PI's final verdict, in all three documents |

The **P×M lane committed concurrently** and interleaved its commits with the above (for example
`b43f749`, the PM-0 audit and PM-1 protocol). Both lanes ran to completion without corrupting
the other: the shared file `docs/research_reviews/SESSION_HANDOVER.md` was edited by both, and
the result kept `PART A` (the closure block and sections A0–A11) and `PART B` (the PM addendum)
intact and separately readable. **This is the one file the two lanes genuinely share.** A
successor that touches it should expect the same interleaving and must re-read it before
editing rather than assuming a stale copy is current.

**Lane ownership.** The P×M lane's files — `config/pm1_protocol.json`, `src/psbinder/pmtask.py`,
`tools/pm0_audit.py`, `tools/pm1_head_selftest.py`, `tests/test_pmtask.py`, `outputs/pm0/`,
`outputs/pm1_head_selftest/`, and the `_pm0_probe*.py` scratch scripts — were never staged or
committed by this session. This session's firewall forbids using that lane's results for any
decision here, and repository discipline forbids touching its files. **Commit by explicit
path, never `git add -A`.**

`outputs/stage1f/b3/submissions/drive_status.json` is modified but deliberately **not**
committed: it is the submission driver's working state, last written by the refused attempt 18.
The refusal itself is archived in `submit_response_18.json`, which is committed.

## A10. Traps worth knowing

* **Never kill a process by name.** `docs/PROCESS_HYGIENE.md` is a permanent rule. Another
  project on this machine runs `tools/run_stage0_v1.py` with live seeds; `*stage0*` matches it.
  Print the command line and path first.
* **This machine is shared.** Live processes observed this session belong to an
  `emg2pose`/`emg2qwerty` project under `C:\emg2pose-venv` and
  `D:\Anaconda3\envs\emg2qwerty` — **not this repository**. Nothing of this project's was
  running at handover.
* **`python` ≠ `py -3`.** `python` is `D:\Anaconda3\python.exe` (3.11.13) and has pytest,
  scipy, parasail, BioPython 1.88 and sklearn. `py -3` has none of them.
* **Do not read `pairwise_alignments.csv.gz` as JSON** — gzipped CSV, 36,585 rows.
* **The Stage 0 apparatus figures are not evidence.** `Delta+ ~ +0.356`, `Delta- ~ +0.032` are
  EXPLORATORY and barred from every protocol choice.
* **Never call a low-mode cell "imputed".** The pre-imputation mask does not exist in this
  deposit.
* **A "fail" verdict is not a licence to repair the model.** No new backbone, layer, pooling,
  fine-tuning, projection, feature selection or alpha search. All of those are a new scientific
  branch and need a PI decision.
* **Do not let the verdict and the diagnostic drift apart.** The verdict without the §7
  diagnostic reads as "ESM is a bad encoder"; the diagnostic without the verdict reads as "the
  probe was wrong". Neither is what was measured.

## A11. First concrete actions for the successor

Nothing is queued. In order:

1. `python -m pytest -q` — confirm 671 pass.
2. `python tools/stage1f_gate_p.py --preflight` — confirm the hashes, the ordering, the 229
   components and all three partitions still verify. Trust a fresh run, not this document.
3. Read `docs/STAGE1F_B_GATE_P.md` §6.1 and §7 — the disclosed judgement and the probe
   diagnostic — before quoting any number from §2–§5.
4. Then wait for the PI on items 1–3 of §3. Do not start from a model: the ladder was decided
   by ridge regression on the frozen matrices, and nothing here says a larger model is the
   missing ingredient.

---

## PART B — P×M interaction branch

## ADDENDUM — the parallel PM branch, `CONDITIONAL-PROTEIN-MATERIAL-GATE-PM-20260921`

> ### PART B UPDATE — PM-1 HAS RUN. READ THIS BOX FIRST.
>
> The PI reviewed PM-0, accepted **PM0-A**, and authorised **one** bounded PM-1 experiment after
> two mandatory amendments. Both were implemented; the run is at `outputs/pm1/pm1_results.json`.
>
> ```
> PM-0   PM0-A — sufficient for a bounded P x M test, with the batch-confound limitation
> PM-1   FAIL under the frozen rule — see B2 for what that does and does not mean
> ```
>
> **Amendments, both implemented before the run.** (1) The Stage-1-style **homology firewall is
> the primary split**: 165 sequences resolved with sha256 provenance, 6 unresolvable accessions
> excluded and never substituted, 153 connected components at `S_short >= 0.30`,
> `max cross-fold S_short 0.2639`, **zero violations across all five declared seeds**. (2) **One
> common ridge grid for both models**, `alpha = 10^-4 ... 10^6` half-decade (21 values), the same
> grouped inner splits for competing models, ties to the larger alpha, boundary selections
> reported.
>
> **Eligible tensor: 146 proteins x 7 material states, 661 observed cells** of 1022, after the
> identity rule, the 6 unresolved accessions, and a minimum of 2 observed material states per
> protein (19 dropped). Material-wise coverage and target dispersion are in the artifact.
>
> **B2 below is the PM-1 result; read it before quoting anything from PART B.** The narrative
> after the box is the PM-0 stage of this branch and is unchanged by PM-1.

### B2. The PM-1 result

Frozen comparison, 25 held-out folds (5 folds x 5 declared seeds), every competing model scored
on the identical held-out observed cells, no imputation anywhere:

```
mean d = MSE_additive - MSE_interaction        +0.08836     (21/25 folds favour interaction)
per repeat            +0.0917, +0.0778, +0.0938, +0.1184, +0.0601  (5/5 positive)
paired bootstrap, 137 homology components      observed +0.03512, 95% CI [-0.03985, +0.11829]
permutation null (200 draws)                   median -0.00148, 95th +0.00342
```

Full report with every number, the control results, the leave-one-material-out sweep and the
claim boundary: **`docs/PM1_RESULTS.md`**.

**Verdict: FAIL under the frozen rule**, because one PASS clause does not hold — the bootstrap
interval contains zero. Every other clause passes: `d > 0`; 5/5 repeats positive; the observed
value is above the permutation null's 95th percentile; no single protein or fold carries it;
**the positive control is recovered** (an injected 0.5-SD interaction gives `d = +0.232`, in
every fold); **the negative control does not win** (`d = -0.007`); and the leakage oracle confirms
the metric can see a real effect.

**How to describe this, and how not to.** The honest sentence is: *the additive account and the
interaction account are not distinguishable at this sample size under this protocol.* It is
**not** "P x M interaction is absent" — the positive control shows the protocol detects an
injected interaction of roughly 2.6x the observed one, and the point estimate is positive in
every repeat. It is **not** evidence about the protein encoder: Gate P is INCONCLUSIVE. It is
**not** a licence to change the encoder, the material encoding, the architecture or the data.

**Which category, per the protocol's A/B/C discipline.** Not A — the controls ran and the positive
control was recovered. Leaning **B**, experimental-design limitation, with the limit now
measured: about 80% of the evidence comes from the 21 proteins detected on all seven material
states, and the high-completeness sensitivity subset (21 proteins, target sd 3.13 against 2.45)
gives `d = +0.124` with 18/25 folds. The per-cell signal is consistent; the per-protein spread is
too wide to resolve it. That is a sample-size and target-dispersion limit, not a demonstrated
absence of the effect.

**Three implementation defects were found and fixed during execution, and they cost several
runs.** All were stale-state or indexing errors in the *reporting* path rather than in the
measurement: a cached primary stage whose fold payload lost rows; a per-protein difference that
indexed fold-local positions as dataset rows (collapsing 146 proteins to 31); and a
runtime-cost defect that made the 200-draw null 50x slower than the mathematics requires. The
primary statistic was invariant across all five invocations at `+0.08836`. The full history —
including a false claim I made about a broadcasting bug that does not exist — is in
`docs/PM1_PROTOCOL.md` §9b and `docs/PM0_IDENTIFIABILITY_AUDIT.md` §5.2.

**First actions for a successor on this branch.**

1. `python tools/pm0_audit.py`, then `python tools/pm1_head_selftest.py` — the apparatus.
2. Read `docs/PM1_PROTOCOL.md` §9b before trusting any number in this part; it lists what was
   wrong and what was re-measured.
3. Do **not** re-run PM-1 looking for a better result. The frozen rule has returned FAIL. A
   different question — more proteins, a designed panel, a human-plasma deposit — is a new branch
   and a PI decision.
4. If PM-1 is ever re-run, delete `outputs/pm1/pm1_stage_*.json` first. A stage cache written by
   an earlier code path was silently reused and corrupted the downstream statistics.

---

> **PREMISE CORRECTED — read this box before the paragraph below.**
>
> This addendum was first written while the fixed-alpha Gate P run stood at FAIL, and it opened
> by reasoning from "the encoder is inadequate". **That premise is void.** The PI reclassified
> the fixed-alpha run as **INCONCLUSIVE — PROBE CONFOUNDED (classification B, not C)**, and the
> probe-fair rerun (Gate P2) also returned **INCONCLUSIVE**. The correct premise is therefore:
>
> **the adequacy of the frozen ESM-480 encoder is UNRESOLVED, not refuted.**
>
> The addendum's conclusions are unchanged by this and are in fact independent of it: a PM-1
> PASS is exploratory under *either* premise, because the conditional assumption the branch was
> built on has **not been confirmed** — which was always the operative condition. A PM-1 FAIL is
> still not attributable to the encoder. The paragraph below has been corrected in place rather
> than left stale, and PART A (`§A0`–`§A11`) is authoritative for every Gate P number.

**The PM branch's standing assumption is unconfirmed, and that is why this addendum is here
rather than in a separate file.** The PM branch ran on the same repository on the same day as a
*separate* session, under the explicit conditional assumption that the frozen ESM-480
representation is adequate. **Gate P has not confirmed it:** the fixed-alpha run was
reclassified INCONCLUSIVE — PROBE CONFOUNDED, and the probe-fair rerun (Gate P2) is also
INCONCLUSIVE, with the primary partition disagreeing with both stability partitions. The
consequences, in the PM branch's own vocabulary:

* A PM-1 **PASS** is retained as **exploratory only** and may not be promoted to a reliable
  P x M conclusion, because the conditional assumption it rests on is unresolved.
* A PM-1 **FAIL** remains informative and is *not* attributable to the protein encoder — which
  is why the PM protocol forbids changing the encoder in response to it.
* The PM branch's audit measurements (coverage, replicate spread, additive decomposition) are
  independent of the encoder and stand regardless of how Gate P settles.

**State at handover (this branch, not the trunk):**

```
PM-0 verdict  PM0-A — SUFFICIENT FOR A BOUNDED P x M TEST, with a stated limitation
PM-1 status   FROZEN, NOT EXECUTED — awaiting PI review of PM-0. No performance number exists.
```

**Primary dataset chosen.** `pride_pxd061584` (the PRIDE deposit of Brouwer et al., *J Hazard
Mater* 2025;495:138908): seven microplastic material states (PVC, PP, PA, PET, PLA, PS 100 nm,
PS 1000 nm) in cell-culture medium with fetal bovine serum, three replicate samples per
material. Under the single-accession identity rule: 171 protein entities × 7 materials, 705 of
1197 cells observed, 151 proteins on ≥2 materials.

**The limitation PM-1 carries.** Each material owns three consecutive LC-MS/MS runs in that
deposit, so material is perfectly recoverable from run order. No contrast inside it separates a
material effect from a batch effect. A PM-1 PASS therefore licenses "a protein-specific
material-panel response", never "a material effect purified of batch".

**Two withdrawn statistics — do not resurrect them.** The first draft of the PM-0 audit
reported a permutation null for the additive decomposition. It was wrong twice: permuting labels
globally across cells destroyed the protein main effect (null ≈200× too large), and the corrected
within-protein permutation still cannot attribute its result — on synthetic data it fires at the
0th percentile for a shared material effect with **no interaction at all**. Both functions were
deleted from `psbinder.pmtask`; the aliasing is re-measured by `tools/pm1_head_selftest.py`
(check `permutation_nulls_are_aliased`). An in-sample decomposition of a two-way matrix cannot
separate `h(M)` from `q(P,M)`; the honest test of `q` is the out-of-sample one the PM-1 protocol
defines.

**New files (PM branch's own scope; committed without touching B3-lane files).**

| path | what it is |
|---|---|
| `src/psbinder/pmtask.py` | P×M tensor schema, loaders, decompositions, the frozen PM-1 head |
| `tools/pm0_audit.py` | the PM-0 audit → `outputs/pm0/pm0_report.{json,md}` |
| `tools/pm1_head_selftest.py` | synthetic checks on the frozen head; reads no real outcome |
| `config/pm1_protocol.json` | the frozen PM-1 design |
| `tests/test_pmtask.py` | 47 tests (suite: 718 passing) |
| `docs/PM0_IDENTIFIABILITY_AUDIT.md`, `docs/PM1_PROTOCOL.md` | the two reports |

**Two findings that touch the trunk.**

1. **PepBD is not a crossed design.** The four `Data__<polymer>.xlsx` panels (≈400k–900k
   12-mers each) share **zero** sequences in every sampled pair, and the four `Results__EDL__`
   panels share nothing at all. They are per-polymer design outputs, not one library evaluated
   against four polymers, so the deposit cannot be rearranged into a peptide × polymer table.
   Any trunk text describing PepBD as a factorial structure should be corrected.
2. **The PLA pristine/aged axis replicates across two deposits.** `pla_corona_2025` and PRIDE
   `PXD060795` are different laboratories measuring the same contrast in human plasma; on 244
   shared accessions the protein-specific ageing responses agree at Pearson r = 0.94,
   Spearman ρ = 0.94 and 96.7% sign agreement. This is the strongest available evidence that a
   protein-specific material response belongs to the protein rather than to one study. It is
   **not** Gate PM: neither deposit supports a test on an unseen material.

**First concrete actions for a session picking the PM branch up.**

1. `python tools/pm0_audit.py` (~1 min) — regenerate `outputs/pm0/` and confirm PM0-A.
2. `python tools/pm1_head_selftest.py` — 8/8 checks must pass; it reads no real outcome.
3. Read `docs/PM0_IDENTIFIABILITY_AUDIT.md` §5 (the withdrawal) before touching any statistic
   about interaction.
4. Do **not** run PM-1 until the PI has reviewed the audit and `config/pm1_protocol.json`, and
   read PART A first: Gate P's status decides how a PASS may be described. At handover it is
   INCONCLUSIVE, so a PASS stays exploratory.
