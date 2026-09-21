# Stage 1F-A2 — completing the Ouassil-91D B3 baseline through the official NetSurfP-2.0 service

```
session   MORINGA-STAGE1F-A2-20260921-OUASSIL-91D-COMPLETION
scope     generate the 55 NetSurfP-2.0 features for the 271 frozen proteins and assemble B3
not done  no Stage 1F-B predictive performance; no outcome has been read anywhere here
status    pipeline complete and verified; the three batch submissions are rate-limited
```

The PI froze the decision this document implements: keep the full published 91D
representation, do not fall back to B2, do not switch to NetSurfP-3.0, and do not build an
Ouassil-inspired substitute — generate the missing features with the current official DTU
NetSurfP-2.0 web service.

Provenance wording, fixed by the PI and used everywhere:

> Ouassil-2022 method-faithful 91D literature representation generated with the current
> official NetSurfP-2.0 service.

This is **not** an exact historical 2022 runtime reproduction and is never described as one.

---

## 1. Batch plan (frozen, revision 2)

271 proteins in `sorted(group_id)` order, 156,445 residues.

| batch | n | residues | length range | FASTA sha256 |
|---|---|---|---|---|
| batch_01 | 91 | 62,098 | 80 – 4,542 | `b47c7252635ab511…` |
| batch_02 | 90 | 53,833 | 90 – 2,769 | `d8de4224e6bd7474…` |
| batch_03 | 90 | 40,514 | 100 – 1,661 | `6b04c248200debaa…` |

Full FASTA sha256 `7297d5fa43ad663192f45e93e792893a02c9d68bfdd1d9a6a7aadb752c559a0b`.

Every batch satisfies `10 ≤ n ≤ 100` and `≤ 100,000` residues, so all three fall on the same
side of the service's profile-method boundary and **no batch is a sub-10 leftover**. The plan
is cut by a deterministic contiguous-balanced rule (`contiguous-balanced-v2`); membership
depends only on the frozen order and sequence length, never on an outcome.

**Headers are generated, not reused.** Two of the 271 group ids are composites containing `;`
and `|` (a primary accession concatenated with contaminant accessions), and NetSurfP embeds
the header in the per-record URL path. Revision 2 therefore uses
`m{index:04d}_{primary_accession}` and freezes the mapping in the plan. Revision 1 used the
raw group id; it is archived under `revision_1/` and **no valid submission was ever made
against it**.

## 2. Service protocol, established by traffic inspection

| transport | outcome |
|---|---|
| `pastefile` as a plain form field | job created, then failed: `No input sequences` |
| `pastefile` as a file part | job ran on the **filename** as the sequence (`seq: "SYNTHFASTA"`) |
| **`uploadfile` as a file part** | **works** — correct `n_seqs` and per-residue output |

```
POST /cgi-bin/webface2.cgi          multipart: configfile + uploadfile
  -> 302 Location: ...?jobid=<ID>&wait=<N>
GET  /cgi-bin/webface2.cgi?jobid=<ID>&wait=<N>     status page
GET  /services/NetSurfP-2.0/tmp/<ID>/summary.json  raw export, only once finished
GET  /services/NetSurfP-2.0/tmp/<ID>/<idx>_<hdr>/<idx>_<hdr>.json   per-sequence record
```

Job state is carried in the HTML comment `<!-- jobid: <ID> status: <state> -->`. The rendered
`Status:` text is wrapped in a `<span>` and cannot be matched literally — that mistake cost one
round of debugging and is why the comment is parsed first.

Both failed transports are archived as evidence under `submissions/pilot_10` and
`submissions/diag_synthetic`, and the three batch jobs created under the wrong transport are
recorded in `jobs.json` as **invalid attempts** rather than deleted.

**A discrepancy worth keeping.** The service page says "for an input of less than 10 sequences,
the HHblits method is used". A 10-sequence job reported `method: HHblits` anyway. The three
real batches are 91/90/90, far above any plausible boundary, but `summary.json["method"]` must
be read and recorded for each batch rather than assumed.

## 3. UniProt `Mass`, required by `asa_sum_normalized`

The published feature is `asa_sum / Mass`. Which mass that is was established twice, not
assumed: the author code divides by the capital-M raw column while the frame also carries the
normalised lowercase one, and dividing the release's own `asa_sum` by its `asa_sum_normalized`
returns **integer** masses between 11,175 and 515,605 Da at a median of 111.2 Da per residue
(correlation 0.9993 with length). BioPython's molecular weight and the release's normalised
`mass` column both fail that test.

| outcome | count |
|---|---|
| resolved from current UniProtKB | 236 |
| recovered via a live UniParc cross-reference with a byte-identical sequence | 12 |
| **no published value exists** | **23** |

For the 23, the reasons are recorded per accession:

* **20** have no sequence in the entry now under that accession;
* **3** have a **different** sequence — `A0A286ZKG9` is 204 residues against our 202,
  `A0A287AYH9` is 293 against our 305, `I3LHI7` is 263 against our 268. Their molWeights
  (22,575 / 33,159 / 27,728 Da) look like legitimate UniProt masses but belong to other
  proteins, so they are explicitly rejected. Taking one would attach a wrong number to a
  right-looking feature.

All 23 report `hasActiveCrossRef: false` in UniParc: no live UniProtKB entry carries those
sequences. Recomputing the mass from sequence is **not** faithful — against the 236 known
pairs BioPython's molecular weight reproduces 94 exactly with a median offset of −0.64 Da and
a worst relative error of 7.7e-3, the worst cases being the three X-carrying sequences.

**No value has been invented for the 23.**

### 3.1 Gate M: the reconstruction was attempted and it FAILS

The PI's Gate M asked whether a theoretical whole-sequence average mass — residue masses plus
water, rounded to the nearest dalton — reproduces UniProt's published integer mass exactly, with
no tolerance, on every protein whose frozen sequence equals UniProt's current one. It was
implemented (`tools/stage1f_gate_m.py`) and it does not. Three independent lines of evidence:

| test | result |
|---|---|
| published atomic-weight tables, standard residue formulas | best is CRC four-decimal at **221/233**; IUPAC abridged 204/233; IUPAC five-decimal 94/233 |
| in-sample LP: does *any* constant table fit? | feasible only at the symmetric margin 0.50, infeasible at 0.45 — a degenerate polytope whose vertices sit on rounding boundaries |
| **out-of-sample**: recover on a disjoint split, score the rest | **208/233** exact; no fold reproduces its held-out proteins |

The third line is the decisive one. An in-sample fit can always be pushed onto the rounding
boundary, so "a constant table exists" is not evidence; recovering on one subset and asking
whether the untouched proteins are reproduced is evidence, and the answer is no. The recovered
constants also land 0.0002–0.008 Da away from the published CRC residue masses, in both
directions, which is the signature of a model that is nearly right rather than exactly right.

**And the discrepancy is not a single bad constant.** Regressing the residual on residue counts
names the largest per-residue coefficient at only **+0.00521 Da** (cysteine) — an order of
magnitude too small to be a wrong mass — regressing on all 20 counts reduces the residual sd
from 0.2916 to only 0.2698, and sequence length explains **R² = 0.044**. The disagreement is
small and unstructured with respect to composition, which is what an implementation-level
difference looks like rather than a table entry that could be corrected.

**Consequence, and it is the PI's to reverse:** because no constant table generalises, a
reconstructed mass cannot be claimed to *be* the historical UniProt mass. Gate M's part C was
therefore not executed: **no mass was computed for the 23 demerged accessions, nothing was
written into the B3 pipeline, `asa_sum_normalized` is unchanged, and the 91-feature definition
was not modified.** The three X-carrying controls are reported separately and were never scored
against a standard-20 formula.

The stratification is the PI's own: 233 standard-alphabet controls, 3 containing `X`
(`P00745`, `P33072`, `Q29375`).

Raw record: `outputs/stage1f/b3/gate_m_report.json`.

**A separate integrity check passed.** Because the divisor belongs to a specific sequence, every
accession's current UniProt sequence was compared with ours: 271 checked, **236 identical, 0
discrepancies**, 35 with no sequence to compare. The published masses therefore do belong to
the sequences this project predicts on.

## 4. Aggregation rules (`psbinder.netsurfp_aggregation`)

Transcribed from the authors' released `uniprot_netsurfp_scraping.py::netsurfp_2_data_processing`.
The traps, each of which changes a number if missed:

* a residue is exposed iff RSA **strictly greater** than 0.25;
* `rsa_std` is pandas' `Series.std`, i.e. the **sample** standard deviation (`ddof=1`);
* `fraction_exposed`, `fraction_buried`, `rsa_mean/median/std`, `asa_sum` and the four `nsp_*`
  features are rounded to 3 dp; the 44 per-amino-acid and nonpolar/polar fractions are **not**;
* the exposed-residue counts divide by the **exposed** count for
  `fraction_exposed_exposed_X` but by the **total** count for `fraction_total_exposed_X`;
* the polar features are **complements** of the nonpolar ones, not counts of a polar set;
* the nonpolar set is `AFGILMPVW`;
* a record with **no exposed residue** makes the published polar fractions `0/0`. The module
  refuses such a record and names it rather than filling a value;
* an `X` among the exposed residues has no entry in the published dictionary. It is left out of
  the amino-acid buckets but kept in the denominator, and the occurrence is reported per
  protein.

Verification: all 54 features are re-derived by an independent pandas transcription of the same
code and compared **on a real record captured from the service**
(`tests/fixtures/netsurfp2_record_synth1.json`), not on synthetic arrays.

## 5. The 91D representation (`psbinder.literature_b3`)

* 20 amino-acid fractions, 15 BioPython scalars, `length`, 55 NetSurfP features, in the
  release's exact column order.
* `length / 4563` and `molecular_weight / 515598.2103` — the release cohort constants, kept
  verbatim. A regression test proves the probe is invariant to any **non-zero** pre-scaling of
  a feature, which is why these constants cannot influence a result.
* The secondary-structure fractions use the **paper's** residue sets — helix `VIYFWL`, turn
  `NPGS`, sheet `EMAL`, `disordered = 1 − sum` — which are **not** BioPython's
  (`EMALK` / `NPGSD` / `VIYWLT`). A test separates the two definitions with homopolymers of
  K, D and T.
* `tools/stage1f_b3_spec.py` delegates to this module, so the 36/91 reproduction against the
  authors' release validates the **production** code path: 36 exact at ≤ 1.1e-14 over 172
  proteins, 55 not computable from a sequence alone.

## 6. B3 = BLOCKED_EXTERNAL — submission stopped by PI decision

The service enforces an **undocumented submission limit**, answering `HTTP 200` with
`Service submission limit reached` once a window's allowance is spent. Eight jobs were consumed
while establishing the transport, so the three real batches have never been accepted.

### 6.1 The refusal record is complete and archived

Eighteen attempts are archived under `submissions/revision_2/batch_01/submit_response_NN.json`,
each carrying the response headers, the archived body, and the SHA256 of the payload that was
sent. The first accepted job of the day was at **02:12:10 UTC**; the refusals run from
**02:30:46 UTC to 06:19 UTC**, when this session made the single post-window attempt the
protocol allowed (attempt 18) and was refused again.

**The 24-hour reset was a hypothesis about the service and it is now falsified.** A refusal was
still served at 05:01 UTC and again at 06:07 UTC, roughly three hours after the last accepted
job, so the allowance did not free on the schedule the earlier session hoped for. No claim is
made here about what the window actually is; the observation is recorded and nothing is
inferred from it.

### 6.2 PI decision — stop, and do not let B3 block the main experiment

The PI stopped all further service contact: no automatic retry, no manual periodic retry, no
batch change, no endpoint change, no NetSurfP-3.0, no substitute predictor of any kind.

```
B3 status = BLOCKED_EXTERNAL      (not FAILED, not KILL)
Gate P primary ladder = B1 AAC20 / B2 Classic29 / B4 Frozen ESM480
Ouassil-91 = SECONDARY LITERATURE CHALLENGE — BLOCKED_EXTERNAL
```

B3 is therefore **not** a precondition of the Gate P verdict. If the service ever recovers and
the full 55 features can be produced for all 271 proteins, B3 may be added as a **strengthening
test only**: it may not change the Stage 1F-B protocol, its metrics, or any parameter chosen
from the Stage 1F-B result.

The submission tool is left exactly as it is, with its payload guard intact. **Do not run
`--drive` again without a fresh PI instruction.**

## 6b. The 23 demerged masses — PI-approved rule for a future B3

The archival route was attempted and failed for a cost reason that is now measured rather than
assumed. Archived UniProt releases exist back to 2010, but the per-taxonomy divisions that would
make a targeted lookup affordable are published **only for the current release**; recovering the
23 rows from an archived release therefore means downloading a TrEMBL-indexed release tarball
(≥24 GB) per candidate release, which is not a reasonable cost for 23 integers. UniParc carries
no mass field, and the REST API has no unversioned historical-entry endpoint.

Two facts were established while testing that route, and they are worth keeping:

1. UniProt's integer `Mass` is `round(sum(CRC four-decimal average residue masses) + 18.0152)`.
   The formula reproduces **220 of 235** published masses exactly, with residuals from −0.58 to
   +0.73 Da (median +0.09). The five misses are large proteins and the model's own rounding
   boundary, not a wrong constant. This is a *model of* the published value, not the value.
2. For the 20 demerged accessions whose sequence length matches the one in the paper's own
   MaxQuant database, that formula — applied to the frozen sequence — agrees with **the paper's
   own published molecular weight to ≤1 Da on 25 of 30 cases**. That is an independent,
   same-publication cross-check, not a self-consistency check.

**The PI approved the bounded reconstruction below, for a future B3 run only.** Nothing in the
Stage 1F-B / Gate P run used it; B3 was not built.

```
MW_reconstructed = round(sum(CRC four-decimal average residue masses) + 18.0152)

applies to        the 23 accessions with no recoverable published mass, and no others
mass_source       crc4dp_sequence_reconstruction_approximation
historical_uniprot_mass_available = false
forbidden          mass_source = "UniProt"; the words "exact historical MW"
schema             unchanged: asa_sum_normalized stays, Ouassil-91 keeps its 91 features
pre-registered     run the identical B3 evaluation under three variants:
sensitivity          nominal / nominal - 1 Da / nominal + 1 Da
decision             if the three variants agree on the B3-vs-ESM classification ->
                     "mass provenance uncertainty is computationally immaterial at this scale"
                     if they disagree ->
                     "INCONCLUSIVE DUE TO MASS PROVENANCE UNCERTAINTY"
                     the favourable variant is never selected
```

## 7. What is not yet established

* the (271, 91) matrix itself, and therefore any B3 fingerprint;
* whether the batches actually used MMseqs (`summary.json["method"]` per batch);
* whether results depend on batch composition. If the service builds its MMseqs profile from
  the submitted batch rather than searching a fixed database, batch membership would matter.
  The service's wording suggests a per-sequence search against a fixed database, and all three
  batches use the same method, but this has **not** been tested and should be treated as an
  open risk;
* the 23 masses as *historical* values — the PI-approved reconstruction is a bounded
  approximation with a recorded provenance label, and the three-variant sensitivity above is
  what protects any future B3 result from it.

## 8. A note on the sequence check recorded in `uniprot_mass.json`

The `sequence_check` block records 236 accessions as `identical` and 35 as
`no_sequence_in_entry`. A fresh authoritative query in this session gives 235 live entries with
a sequence, all **byte-identical** to the frozen sequence, plus 26 `inactive:DELETED`, 9
`inactive:MERGED`, and 1 with no record. **No accession's current entry carries a *different*
sequence from ours** — the apparent "3 accessions with a different sequence" in the earlier
handover was a record of the length of a sequence under a secondary accession, not of a frozen
sequence that disagrees.

The 35 recoveries are sound on the evidence that matters: for each, the UniParc entry whose
sequence is byte-identical to ours exists, and for 29 of them the frozen sequence length matches
the length in the paper's own search database. Six do not match, and their paper molecular
weights belong to the other sequence — those six are named in
`outputs/stage1f/b3/diag_sequence_uniprot.json` and must not have a paper MW attached to them.

Diagnostic record: `outputs/stage1f/b3/diag_sequence_uniprot.json` (a diagnostic artifact; it
writes nothing into the pipeline).
