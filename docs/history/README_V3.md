# Moringa PS Binder — V3

An evidence-aware **protein × plastic surface × environment** adsorption-potential
system.

It is not a trained binding-probability model and it does not predict removal from
binding. It answers one question through three independent branches that are
reported side by side and never merged:

```
                    protein sequence + plastic surface + environment
                                        |
        +-------------------------------+-------------------------------+
        |                               |                               |
  EVIDENCE RETRIEVAL          KNOWN-MECHANISM (prior)           environment/plastic
  identity, structure,        named, signed, provenance-        context vector
  published experiments       tagged concept terms                      |
        |                               |                               |
  EVIDENCE ASSESSMENT          prior_logit                    LEARNED RESIDUAL
  match, quality, source              |                        (bounded, currently 0)
        |                               +---------------+---------------+
        |                                       |
        |                          MODEL-ONLY PREDICTION  (branch A)
        |                                       |
        +------------------> COMPARISON (branch C) <-------------------+
                                    |
                    EVIDENCE-INFORMED ASSESSMENT + possible
                    disagreement drivers + next best experiment
```

**Retrieve → Evaluate → Independently Predict → Compare → Explain → Synthesise**

## Two corrections relative to v0.2

1. **Experimental evidence no longer overrides the model.** A published result is
   evidence, not a truth label. Conditions always differ, methods carry bias, studies
   can be wrong, and the most valuable signal this project can produce is a
   *disagreement* between an independent model and a measurement. The model-only
   prediction is computed from inputs that cannot contain an outcome label, and both
   results are always printed.
2. **The diagnostic cases are not fitting targets.** Lysozyme Case A is expected to
   disagree for now. The system reports the disagreement and the candidate drivers
   instead of tuning a constant until it passes.

## Quick start

Python 3.10+, no third-party packages required for the default path.

```powershell
$env:PYTHONPATH = "src"

# three-branch assessment
py -3 -m psbinder rank inputs/query_002.fasta --out-dir outputs/run_01 --write-ledger `
    --polymer PS --form particle --functional-group sulfate --particle-diameter-nm 100 `
    --ph 7.0 --ionic-strength-m 0.01 --temperature-c 25 `
    --protein-concentration-mg-ml 0.1 --plastic-concentration-mg-ml 0.1 `
    --incubation-time-h 18 --buffer "10 mM phosphate" --solution-volume-ml 1.0

py -3 -m psbinder ledger                     # what every number is and where it came from
py -3 -m psbinder validate                   # diagnostic cases + sensitivity sweep
py -3 -m psbinder rank ... --no-evidence     # model-only mode (no observation file is read)
py -3 -m psbinder rank ... --offline         # cached/local only, no sockets
py -3 -m psbinder rank-v1 ...                # V1 legacy ranker, still reproducible
```

## What a run produces

| file | content |
|---|---|
| `report.html` | three-branch report; every quantity tagged measured / retrieved / inferred / predicted |
| `assessment.txt` | the same content as text, in the required section order |
| `assessment.csv` | one row per protein: model-only, evidence, comparison, endpoints |
| `details.json` | full per-protein record including every mechanism term and its provenance |
| `coefficient_ledger.json` | optional; the provenance of every constant used |
| `run_manifest.json` | versions, hashes, retrieval and learned-branch state, split counts, limitations |

## Status of each branch

| branch | state |
|---|---|
| retrieval (protein, structure, material) | working; RCSB sequence search + UniProt annotation + AlphaFold DB, cached, offline-capable |
| evidence assessment | working; three-axis matching, quality assessment, split tags |
| conflict analysis | working; drivers, unverifiable axes, next experiment |
| mechanism prior | working; 8 named signed terms, 0 fitted coefficients |
| learned branch | **implemented, untrained, contributes exactly zero** (`insufficient_data`) |

## Two interpreters

The repository's own interpreter deliberately has no deep-learning stack. The
pretrained protein encoder runs in an isolated environment and is reached through a
subprocess bridge (`src/psbinder/esm_worker.py`), so nothing here pollutes the user's
Python installation.

```powershell
# the isolated environment used for ESM-2 and for reading .xlsx datasets
py -3 -m venv --without-pip D:\moringa-venv
D:\moringa-venv\Scripts\python.exe -m ensurepip --default-pip
D:\moringa-venv\Scripts\python.exe -m pip install -i https://mirrors.ustc.edu.cn/pypi/simple/ `
    torch numpy scipy scikit-learn transformers safetensors openpyxl
```

Verified versions in this workspace: torch 2.14.0+cpu, transformers 5.17.0,
numpy 2.4.6, openpyxl 3.1.5. ESM-2 (`facebook/esm2_t12_35M_UR50D`, 33.5M parameters,
480-dimensional embeddings) runs at ~0.09 s per forward pass on CPU, and a cold start
including the model load is about 45 s. Embeddings are cached on disk.

If the isolated environment is absent, the deep branch reports `unavailable` with the
exact reason. It never substitutes a random or stand-in vector for a pretrained model.

```powershell
py -3 -m psbinder rank ... --embedding-backend esm   # use the real encoder
py -3 -m psbinder env                                # report backend availability
```

## Datasets

Raw files live in `data/raw/` and are converted into a tiered registry
(`src/psbinder/registry.py`) where every sample carries its label provenance:

| tier | meaning | may calibrate |
|---|---|---|
| `EXPERIMENTAL_DIRECT` | a direct measurement of the target quantity | yes |
| `EXPERIMENTAL_INDIRECT` | an experimental readout of a different endpoint | no |
| `PHAGE_DISPLAY_POSITIVE` | peptide recovered by selection | no |
| `WEAK_NEGATIVE` | negative **by construction**, not a verified non-binder | no |
| `SIMULATION` | docking or biophysical calculation | no |
| `OWN_EXPERIMENT` | this project's own measurement | yes |

`assert_label_use_is_legal()` enforces this, so a simulation label cannot silently
become calibration data. See `docs/DATASET_AUDIT.md` for counts, label semantics and
what each dataset can and cannot support.

```powershell
D:\moringa-venv\Scripts\python.exe tools\dataset_audit.py    # counts, splits, leakage
D:\moringa-venv\Scripts\python.exe tools\esm_vs_prior.py     # the three baselines
```

## Scientific boundaries

- No layer is a calibrated binding probability. See `docs/CALIBRATION_V0_2.md`.
- The model-only prediction is never modified by retrieved evidence.
- A structure covering less than half the query cannot produce an adsorption call.
- Binding, aggregation and removal are separate endpoints; removal is never inferred.
- Unknown is a first-class answer, and confidence is capped by the weakest of model,
  evidence, domain and completeness.
- Surface charge, oxidation state and particle size are never invented: supplied,
  retrieved, or reported as unknown. A literature preset is labelled as one.
- A study used for training may never afterwards be called independent validation
  evidence; split leakage is detected and reported.
- Attention alone is never a binding-site claim; attribution requires mutagenesis or
  masking sensitivity.

## Layout

```
src/psbinder/
  netio.py               cached HTTP client (offline-capable)
  evidence.py            evidence vocabulary and structure grading
  protein_retrieval.py   identity, PDB/AlphaFold retrieval, alignment, family mapping
  observations.py        observation schema: targets, quality, splits
  published.py           three-axis evidence matching (never overrides)
  conflict.py            model <-> evidence comparison and drivers
  structio.py            PDB parsing
  surface.py             Shrake-Rupley SASA, exposure, spatial contact clusters
  mechanism.py           known-mechanism branch with per-coefficient provenance
  plastic.py             surface descriptors, Grahame potential, presets
  environment.py         ionic strength, Debye length, available surface area
  interaction.py         screened electrostatics + hydrophobic contact energetics
  embeddings.py          representation backends, context vector, disk cache
  deepbranch.py          residual head, bounded fusion, training
  uncertainty.py         four-component uncertainty and Unknown handling
  rigor.py               value provenance and capability reporting
  ledger.py              the coefficient ledger
  analysis.py            orchestration; enforces the model/evidence separation
  report_v3.py           the redesigned report
  validation.py          diagnostic cases and sensitivity sweeps
  cli.py                 command line
data/published_observations.jsonl    curated observations (citation required)
docs/ARCHITECTURE_V3.md              the three-branch design
docs/LEARNING_PLAN.md                dataset, split and acceptance rules for training
docs/CALIBRATION_V0_2.md             what is verified, assumed, and still missing
structures/  cache/                  coordinates and response caches
```

## Tests

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests -q
```

375 offline tests, all passing. Beyond the physics and retrieval regressions they
cover the architecture itself: that evidence cannot override the model, that the
model-only path cannot read an outcome label, that endpoints stay separate, that
split leakage is detected, that a partial structure cannot issue a call, and that an
untrained learned branch contributes exactly zero.

**Use pytest, not `unittest discover`.** Six test modules define plain classes with no
base class, so `python -m unittest discover -s tests` collects only the 186 methods in
the eight `unittest.TestCase` modules and reports `OK` while skipping the other 189.
Both counts are real; pytest executes all 375. Verified in
`docs/STAGE0_VERIFICATION.md`.

The interpreter matters too: `python` (Anaconda, 3.11.13) has scipy, scikit-learn and
pytest, while `py -3` (`D:\python\python.exe`) has none of them and fails at import.

