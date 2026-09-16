# Physics Corrections after Review

Status: **IMPLEMENTED · EXECUTED · 34 tests in `tests/test_physics_corrections.py`**

Five corrections to rules that had been written too strongly. Each one would have caused a
real error later rather than an error now, which is why they are recorded here in full.

The governing distinction, stated once:

> **A raw input variable is parsed exactly once. It may then drive several distinct,
> explicitly declared causal pathways.** Avoiding double counting is about not parsing the
> same measurement twice and pretending two mechanisms each discovered it. It is not a
> licence to declare that a physical variable has only one effect.

---

## 1. Ionic strength has one parse and several pathways

**What was wrong.** `EnvironmentState` carried the comment *"kappa and the Debye length are
the ONLY consumers of ionic strength"*, and the `debye_length` field recorded *"the ONLY
consumer of ionic strength; no separate ionic-strength score exists anywhere"*. A test
asserted it.

That sentence is false as physics. Ionic strength also acts through:

* ion-specific Hofmeister behaviour — salting-in and salting-out at the interface;
* protein stability, via screening of intramolecular charge–charge interactions;
* shifts in the apparent pKa of surface functional groups;
* the structure of water at a hydrophobic surface;
* protein conformational state.

**Why it mattered.** Written as a rule, it would have blocked every one of those later. A
future contributor adding a Hofmeister term would have found a test saying the term must not
exist, and the path of least resistance would have been to delete the physics rather than
challenge the test.

**What it is now.** `IONIC_PATHS` declares five pathways with one `modelled` flag:

| derives | mechanism | modelled |
|---|---|---|
| `kappa_per_nm / debye_length_nm` | electrostatic screening | **yes** |
| `hofmeister_series_position` | ion-specific salting-in / out | no |
| `protein_stability_shift` | screening of intramolecular charge pairs | no |
| `surface_group_ionisation` | apparent pKa shift of surface groups | no |
| `hydration_water_structure` | structured water at a hydrophobic surface | no |

Each unmodelled path carries the reason it is not modelled, and those reasons are real data
limitations: Hofmeister needs the identity and concentration of each ion, which most sources
do not report, and ionic strength alone cannot determine it.

`EnvironmentState.causal_paths` is populated on every build, with `modelled_paths()`,
`unmodelled_paths()` and `consumers_of(raw)` for introspection. "V1 models screening only" is
now a statement about **coverage**, not a prohibition, and adding a pathway later is filling
in a declared slot rather than contradicting a rule.

---

## 2. pH likewise: one parse, several pathways

`PH_PATHS` declares three, one modelled:

| derives | mechanism | modelled |
|---|---|---|
| protein residue protonation | side-chain and terminus charge | **yes** |
| surface functional-group protonation | charge and H-bond character of the surface | no |
| protein conformational state | pH-driven unfolding, changing exposed contact area | no |

The rule was never "pH may act only once" — it was "pH may not be added as a score". The
correct statement is that pH is parsed once and may change both sides of the interface
through separate, named paths. The surface path is currently handled only through the preset
functional group, because a surface pKa is not available for these materials, and that gap is
now recorded rather than implied.

---

## 3. The W/F/Y split is accounting, not physics

**What was wrong.** The patch descriptors were described as *"mutually exclusive mechanistic
descriptors"*, and the docs said W/F/Y were *"excluded"* from the hydrophobic fraction. Read
as physics that says aromatic residues are not hydrophobic, which is false — tryptophan is
among the most hydrophobic residues there is.

**What it is now.** The module docstring, the `NON_AROMATIC_HYDROPHOBIC` constant and the
`Patch` class all state that:

* W, F and Y are removed from `H` and counted only in `A` so that **a residue is not priced
  twice in one additive model**;
* this is an **accounting** orthogonalisation and implies nothing about the physics;
* `x_hydrophobic` and `x_aromatic` are therefore **not two independent physical free
  energies** and must never be fitted as though they were.

The consequence for later work is recorded in the source: moving to real free-energy
parameters requires abandoning this split and handling the overlap explicitly — one
dispersion term for aromatic-plus-aliphatic contact, with ring stacking as a separate
orientational term. Tests assert that the warning text is present, so the accounting framing
cannot be quietly dropped.

---

## 4. The Analog Expert now has two layers

**What was wrong.** Surface chemistry was a hard gate. Endpoint as a hard gate is right —
binding is not evidence about removal — but materials are not all-or-nothing. Pristine and
oxidised polystyrene are not the same surface, and they are also not unrelated.

**The two layers.**

```
K_strict   = Q · S_P · S_E · 1(M_i ≈ M_q) · 1(k_i = k_q)     -> may predict
K_transfer = Q · S_P · S_M · S_E · 1(k_i = k_q)             -> supporting only
```

Only the strict layer enters the estimate. The transfer layer is reported beside it with
`supporting_only = True`, is excluded from `N_eff` and from `confidence`, and cannot raise
either.

`material_similarity` returns `(similarity, transferable, detail)`:

* a **different polymer backbone is never transferable** — polyethylene is not a modified
  polystyrene, and no similarity on the other axes makes it one;
* within a shared backbone the comparison uses **declared** group relationships from
  `GROUP_TRANSFERABILITY`, each of which is a physical statement someone made
  (`none ↔ hydroxyl` 0.55 for oxidation, `none ↔ sulfate` 0.35 because sulfonation changes
  charge as well as chemistry);
* an **undeclared pair is refused**, not given an invented closeness. The refusal lists the
  declared pairs so the omission is visible;
* the continuous axes are the ones sources actually report — zeta potential and particle
  diameter — which is what will distinguish the differently charged and sized polystyrene
  particles of a single corona study.

### Unit inflation in the supporting layer

The first real run reported **55** supporting cases. Almost all were rows from one study.
Fifty-five rows read as fifty-five supporting studies when they are one, which is the same
inflation `N_eff` exists to prevent for the strict layer. `diversify()` now keeps the
strongest case per independent series and records `rows_in_series`. The same query now
reports **5 related-material series**.

Measured on the real bank, lysozyme on sulfate PS at pH 7:

| | strict | transfer |
|---|---|---|
| cases | 0 | 5 series (from 55 rows) |
| prediction | `None` | not used |
| confidence | Low | cannot contribute |

Under `allow_unspecified_group=True` the strict layer finds 5 cases with `N_eff = 1.0`, and
the plain-PS lysozyme observation at pH 4.8 is reported as 1 transfer series rather than
being discarded or pooled.

---

## 5. Fusion is now evaluated nested

**What was wrong.** The signal gate and the weights were chosen on the same out-of-fold
matrix that produced the reported number. As experts are added this becomes a real bias:
with enough experts one will correlate with the target by chance, the gate will admit it,
and the reported fit will include it.

**What it is now.** `nested_grouped_cv` removes each outer unit entirely, runs the gate and
the weight fit inside what remains, then applies the frozen procedure to the outer unit
exactly once. `fuse_experts` is documented as the inner loop, with a warning that its numbers
describe the fitting data.

A refusal inside a fold is part of the procedure and propagates: the outer fold is then
predicted by the training mean, which is what "report the experts separately" means when a
single number is required. Every fold records its decision.

Every score is reported as **skill against a constant predictor**, `1 − RMSE/constant_RMSE`,
because on a narrow target the mean is a strong baseline and an RMSE alone hides that. The
tests demonstrate the selection effect directly: with pure-noise experts the inner gate still
admits them on some folds, and the outer skill stays below 0.2 — which is precisely why the
gate is not evidence and the outer score is.

---

## What is still not modelled

Recorded here so the gaps are explicit rather than implied by silence:

* all four non-screening ionic pathways;
* surface group protonation and pH-driven conformational change;
* a real free-energy treatment of the aromatic / aliphatic contact overlap;
* any material pair not in `GROUP_TRANSFERABILITY`.

Adding each is now filling a declared slot with evidence, not reversing a decision.
