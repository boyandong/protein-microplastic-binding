# Session handover — Gate P: Protein representation adequacy

```
session retired   PROTEIN-REPRESENTATION-GATE-P-20260921
next session      MORINGA-<PHASE>-<YYYYMMDD>-<PURPOSE>   (the choice of phase is the PI's)
written           2026-09-21
head              902308b (harness + report) then b3ef49f (artifacts)
```

Read `docs/STAGE1F_B_GATE_P.md` first — it is the Gate P report and the reference for every
number below. Then `docs/STAGE1F_A_BASELINES.md` (the ladder and the probe) and
`docs/STAGE1F_A2_B3_SERVICE.md` (why B3 is blocked, and the approved mass rule). The Stage 1
trunk documents (`docs/STAGE1_RESULTS.md`, `docs/STAGE1D_SPECIES_DIAGNOSTIC.md`,
`docs/STAGE1E_LOW_MODE_SENSITIVITY.md`) are unchanged by this session. This file records only
what a successor must know that those documents do not.

## 0. The one thing that matters

**Gate P = FAIL.** Under the frozen probe, the frozen ESM-480 representation is not an
adequate default Protein encoder: Classic29 (29 sequence-only descriptors) is stably and
clearly better on all three frozen partitions, and the ESM arm fails to beat a constant
training-mean predictor on **0 of its 15 held-out folds**.

```
primary partition 20240917, weighted within-fold rho
  B1 AAC20      +0.3746
  B2 Classic29  +0.3884
  B3 Ouassil-91 BLOCKED_EXTERNAL - not run
  B4 ESM480     +0.1859
  B4 - B2 = -0.2024   95% percentile CI [-0.3629, -0.0468]
  B2 - B1 = +0.0138   interval contains zero
```

**And the qualification that governs how that may be used, which matters as much as the
verdict.** An unscaled-ridge diagnostic reproduces Stage 1's number for the *same matrix*
exactly:

```
                    20240917   20240918   20240919
B4 ESM480            0.3104     0.2983     0.3363     <- Stage 1's recorded +0.3104
B2 Classic29         0.3170     0.3145     0.3162
B1 AAC20             0.3133     0.3412     0.3347
```

Unscaled, the three arms are **indistinguishable** (spread 0.007). Scaled with the frozen
probe, ESM drops 0.12 while B1 and B2 do not move. **The 0.31 → 0.19 shift is a property of
the probe, not of the representation.** Standardising 480 ESM dimensions before a penalty
fixed at alpha = 1.0 compresses the high-variance signal directions and inflates the
near-noise ones; ESM's RMSE going worse than a constant is that signature, and it appears in
no other arm.

So the accurate sentence is: **the frozen ESM is not adequate as the Protein encoder *under
this probe***, and the probe is the largest single lever on the answer. Do not report the
verdict without the diagnostic, and do not report the diagnostic as a rescue — it is not an
arm, it feeds no verdict and no reported number.

**The verdict rests on one interpretive step, disclosed in §6.1 of the report.** The PI's
FAIL clause needs "ESM weak or unstable" and the PI did not freeze a definition of *weak*.
This session operationalised it as "fails to beat the training-mean RMSE baseline on every
fold" — which fires on 0/15. That definition was written *after* the numbers were known. Under
the stricter reading (*weak* = unstable, or near-zero rank correlation) the correct label is
**INCONCLUSIVE**. The measurements do not change; only the label does. The PI has not yet
ruled on this and it is the first open decision.

## 0b. B3 = BLOCKED_EXTERNAL, and the service is closed

The PI stopped all NetSurfP-2.0 contact: no retry, no batch change, no endpoint change, no
NetSurfP-3.0, no substitute predictor. **Do not run `tools/stage1f_b3_submit.py --drive`
without a fresh PI instruction.**

Eighteen refusals are archived. The 24-hour-reset hypothesis from the previous session is
**falsified**: a refusal was still served at 05:01 UTC and again at 06:07 UTC, three hours
after the last accepted job. B3 has never been submitted successfully and has zero of its 55
NetSurfP features.

If the service ever recovers, B3 may be added as a **strengthening test only** — it may not
change the Stage 1F-B protocol, its metrics, or any parameter chosen from the Gate P result.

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

## 0c. A correction to the previous handover's protein-sequence record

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

## 1. Verified state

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

## 2. Two defects this session found in its own harness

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

## 3. What is live now, in priority order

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

## 4. Repository state

Two commits carry this session: `902308b` (harness, report, STOP record) and `b3ef49f`
(Gate-P artifacts, refusal 18). The working tree is otherwise clean **except for a parallel
PM lane**, which this session did not touch, did not stage and did not commit:

```
?? config/pm1_protocol.json          ?? tools/pm0_audit.py
?? src/psbinder/pmtask.py            ?? tools/pm1_head_selftest.py
?? tools/_pm0_probe*.py (17 files)   ?? tools/_tmp_pxd061584_probe.py
?? outputs/pm0/  outputs/pm1_head_selftest/
```

**Lane ownership.** Those files appeared in the worktree while this session ran and belong to
the P×M lane. This session's firewall forbids using that lane's results for any decision here,
and repository discipline forbids touching its files. A successor should keep the same
boundary: commit by explicit path, never `git add -A`.

`outputs/stage1f/b3/submissions/drive_status.json` is modified but deliberately **not**
committed: it is the submission driver's working state, last written by the refused attempt 18.
The refusal itself is archived in `submit_response_18.json`, which is committed.

## 5. Traps worth knowing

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

## 6. First concrete actions for the successor

Nothing is queued. In order:

1. `python -m pytest -q` — confirm 671 pass.
2. `python tools/stage1f_gate_p.py --preflight` — confirm the hashes, the ordering, the 229
   components and all three partitions still verify. Trust a fresh run, not this document.
3. Read `docs/STAGE1F_B_GATE_P.md` §6.1 and §7 — the disclosed judgement and the probe
   diagnostic — before quoting any number from §2–§5.
4. Then wait for the PI on items 1–3 of §3. Do not start from a model: the ladder was decided
   by ridge regression on the frozen matrices, and nothing here says a larger model is the
   missing ingredient.
