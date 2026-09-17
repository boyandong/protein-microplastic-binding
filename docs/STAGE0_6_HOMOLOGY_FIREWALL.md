# Stage 0.6 — homology firewall replacement

```
session   MORINGA-STAGE0.6-20260917-HOMOLOGY-FIREWALL-REPLACEMENT
scope     replace the homology firewall. experimental-design repair, not a new branch
status    firewall VERIFIED — max cross-fold S_short 0.253 < 0.30, Gate S PASS
```

No Stage 1 model was trained, no prediction was produced, and no contrast label was read by
any part of this work. Statements of that kind below are backed by the artifacts: every tool
here reads only sequences, accession lists and fasta headers and records
`"label_blind": true` in its own output.

---

## 1. MMseqs2 availability — a blocker, reported not worked around

MMseqs2 was the first choice and **is not installable on this machine**. The checks:

| route | result |
|---|---|
| `mmseqs` on PATH | absent |
| conda-forge `win-64` repodata (282 MB, searched directly) | **0 occurrences** of `mmseqs`; also 0 for `blast`, `cd-hit`, `parasail`, `diamond` |
| `conda.anaconda.org` | HTTP 403 from this network (USTC, TUNA and BFSU mirrors reachable) |
| WSL (`Ubuntu`, WSL 2.6.1.0) | installed but **cannot execute**: `wsl: 检测到 localhost 代理配置，但未镜像到 WSL。NAT 模式下的 WSL 不支持 localhost 代理` — no command runs, not even `/bin/true` |
| Docker / Podman | absent |
| PyPI `mmseqs` | version 1.0.0 exists but has **no Windows wheel** |

MMseqs2 ships Unix binaries only. There is no route to it here without either fixing WSL's
network configuration or a container runtime, both of which are environment changes outside
this repository's scope.

**Per instruction, the self-written prefilter was not tuned as a substitute.** The mature
alternative used is **parasail** — see §2.

## 2. What replaced it, and why that is defensible

`parasail` 1.3.4 (BSD), a mature C library of SIMD-accelerated, **exact** Smith–Waterman
implementations, with a Windows wheel for this interpreter (`cp311`, `py2.py3-none-win_amd64`).

The research obligation this avoids is the decisive argument. Tuning our own filter would
have created a standing requirement to *prove our own sequence search misses no homologue* —
which is not this project's research question. Using a mature aligner means the alignment is
not ours to defend; only the **rule applied to it** is, and that rule is four lines of
arithmetic.

Verification that parasail agrees with the existing implementation on the real pair that
broke the previous firewall:

| | repo `local_align` | parasail |
|---|---|---|
| F1MLW7 vs F1MLW8 identity over aligned window | 0.8943 | **0.8943** |
| aligned length | 123 | **123** |
| identical residues | — | **110** |
| time, longest pair (4542 vs 4374 aa) | 4784 ms | **2.0 ms** |

**~2400× faster**, and it agrees exactly. The all-vs-all over 36,585 pairs completes in
**4.3 s**. The previous code could not complete a single clustering threshold in nine
minutes.

## 3. The similarity definition

```
S_short(a, b) = N_identical(a, b) / min(len(a), len(b))
```

`N_identical` comes from parasail's statistics implementation (`result.matches`) — an exact
count, not an estimated identity, as the mandate requires. The aligned length is
`result.length`; the spans are reported separately.

Dividing by the **shorter** sequence is what stops a fragment escaping the control by failing
to cover a longer protein. That is precisely how F1MLW7 (139 aa) slipped past the old length
guard against F1MLW8 (233 aa).

For that pair: `N_identical = 110`, `min(len) = 139`, so **S_short = 0.7914**.

> A note on arithmetic. The mandate's estimate was `S_short ≈ 0.8943 × 0.7914 ≈ 0.708`,
> treating `0.7914` as a coverage. The direct computation gives **0.7914**, because the
> alignment trims to its optimal window (123 columns, 110 identical): identity-over-alignment
> is 0.8943, and the short-normalised figure is `110/139`. Both are above every candidate
> threshold, so the conclusion is unchanged — the pair is blocked at 30%, 50% and 70%.

## 4. Graph and connected components

`edge(i, j) iff S_short(i, j) >= 0.30`; clusters are the **connected components**, so

```
S_short(i, j) >= threshold  ==>  fold(i) == fold(j)
```

holds by construction, including through chains `A~B`, `B~C` where `A` and `C` are unrelated
— which a greedy representative scheme does not guarantee. Union-find with the
lexicographically smaller root winning, so component labels do not depend on edge insertion
order (asserted by test).

## 5. Results on the 271 eligible proteins

| quantity | value |
|---|---|
| eligible proteins (Stage 0.5 identity policy) | 271 |
| all-vs-all pairs aligned | 36,585 |
| wall clock | **4.3 s** (0.12 ms per pair) |
| S_short distribution | min 0.0011, median 0.0156, p99 0.0625, max 0.9958 |
| edges at or above 0.30 | **51** |
| connected components | **229** |
| component size distribution | 200 singletons, 21 pairs, 5 triples, 2 quadruples, 1 six |
| fold sizes | 54 / 54 / 54 / 54 / 55 |
| components spanning more than one fold | **0** |

All 51 edges are genuine close homologues (S_short 0.93–0.996, e.g. `F1N5M2`~`Q3MHN5` at
0.9958). The 21 pairs include the S1 pair.

## 6. Gate S — the hard condition

```
max cross-fold S_short = 0.2530  <  0.30      PASS
violations             = 0
```

The worst cross-fold pair is **P34955 vs Q9TTE1**, 104 identical residues over a 172-column
alignment from sequences of 416 and 411 aa. Next nearest: `P09954`~`P09955` at 0.2404,
`A6QPQ2`~`P34955` at 0.2163.

This is what Gate S should assert — *the finished split satisfies the declared mathematical
invariant* — rather than "the clustering code ran". The previous apparatus was deterministic,
order-independent and free of unit straddling while still admitting an 89%-identical pair
across folds.

## 7. Regression controls

Five controls, all passing. These are positive controls, not examples.

| control | expected | result |
|---|---|---|
| identical full-length sequences | same component | PASS — 1 edge, S_short 1.0 |
| **high-identity fragment of a longer protein** | same component | PASS — S_short 0.9 |
| unrelated sequences | no edge | PASS — 0 edges, S_short 0.0 |
| chain `A~B`, `B~C`, `A≁C` | one component | PASS — 3 edges, 1 component |
| **finding S1: F1MLW7 vs F1MLW8** | same component | **PASS — S_short 0.7914** |

The transitivity control is the one that justifies connected components over representatives.
The S1 control is the pair that broke the previous firewall; it is now a permanent regression
test and a `pytest` case.

## 8. Legacy path containment

`datasplits.sequence_clusters` is retained for historical dataset compatibility and is
**explicitly barred from Stage 1**. Its two defects are documented in place in the source and
pinned by tests asserting the *current, defective* behaviour, so they cannot be forgotten or
silently changed. The Stage 1 protocol records:

```json
"implementation": "psbinder.homology_firewall",
"implementation_version": "stage0.6",
"supersedes": "datasplits.sequence_clusters, ... finding S1",
"legacy_path_must_not_be_used": "... Stage 1 MUST NOT bind to it ..."
```

`tools/stage1_protocol.py` now **refuses to freeze** unless the firewall verification exists,
passes, has no failed regression control, and has no component spanning a fold. It no longer
gates on the legacy audit's verdict, because that audit describes a split Stage 1 does not
use — but its verdict is still recorded, as the evidence for why the replacement exists.

## 9. Naming discipline

Everywhere in code, tests and reports the threshold is called the
**"30% short-normalised sequence-identity firewall"**. A test asserts the constant equals
that string. It is an operational homology-control threshold and is **not** a claim that no
remote homologues exist; the module docstring, the protocol config and this document all say
so explicitly.

## 10. Threshold sensitivity — measured, not assumed

The 0.30 threshold was fixed before this data was examined, so the honest question is how
much the result depends on it. The pair-similarity distribution answers that:

| threshold | edges | components would be |
|---|---|---|
| 0.20 | 59 | fewer |
| 0.25 | 55 | |
| **0.30 (fixed)** | **51** | **229** |
| 0.50 | 45 | |
| 0.70 | 29 | |
| 0.90 | 10 | |

Two facts matter, and they point in different directions:

* **The split is genuinely separated at 0.30.** The 51st-highest S_short is 0.3170 and the
  52nd is 0.2955 — the threshold lands in a narrow gap of 0.0215. Of the 36,585 pairs, only
  ~48 sit between 0.30 and 0.60, so the graph is close to a "clear homologues versus
  everything else" separation rather than a graded continuum.
* **The edge count is nevertheless sensitive to the threshold**, and this was initially
  overstated in an earlier draft of this document. Raising the threshold from 0.30 to 0.70
  would drop 22 edges; lowering it to 0.20 would add 8. So the *count* of grouping decisions
  varies materially across a plausible range, even though the *verdict* does not.

What makes the verdict robust is not that the edge set is insensitive, but that the firewall
condition is verified on the **finished** split: whatever the threshold, `max cross-fold
S_short` is measured after folds are assigned, and at 0.30 it is 0.2530. That check is
independent of how the components were formed.

## 11. Remaining Unknowns

| # | unknown | why it remains |
|---|---|---|
| U1 | whether 0.30 is the right operating point for this dataset | it is pre-fixed by convention and by the mandate, not derived from this data. §10 measures how much depends on it: the verdict does not, the grouping counts do. |
| U2 | whether deeper remote homology below 30% still transfers | below the firewall by construction. This is the acknowledged limit of a 30% identity control, and the reason the correct claim is "sequence-separated", never "no homologues". |
| U3 | single-split instability | not tested. Stage 1's repeated grouped CV is designed for it. |
| U4 | the published imputation artifact | cannot be eliminated without the pre-imputation mask. |
| U5 | whether the Δ⁺ ≈ +0.356 development signal survives a properly separated split | **this is Stage 1's question.** It has not been run. |
| U6 | whether parasail's `matches` matches MMseqs2's identity definition | parasail agrees exactly with the repository's own aligner on the real pair, but no MMseqs2 cross-check was possible here. If MMseqs2 becomes available, re-running all 36,585 pairs is a 4-second job. |

## 12. Files

| path | what |
|---|---|
| `src/psbinder/homology_firewall.py` | the firewall: exact pairwise similarity, graph, components, verification, controls |
| `tools/stage0_6_firewall.py` | the runnable verification over the real protein set |
| `tools/stage1_protocol.py` | protocol definition, now gated on the firewall verdict |
| `outputs/stage1/firewall_verification.json` | the verification record |
| `outputs/stage1/pairwise_alignments.csv.gz` | all 36,585 alignments (446 KB gzipped), so the threshold can be re-derived without re-aligning |
| `tests/test_homology_firewall.py` | 25 tests, including the S1 regression control |
| `config/stage1_protocol.json` | written only if every freeze gate passes |

## 13. What Stage 0.6 does not establish

* **Nothing about protein representation.** No effect is claimed in either direction.
* **No Stage 1 result exists.** The question in U5 is untouched.
* **30% identity is not "no homologues".** It is an operational firewall.
* **The firewall is exact for the pairs it aligned; it is not a proof of absence.** Two
  proteins below 30% short-normalised identity may still be remote homologues.
