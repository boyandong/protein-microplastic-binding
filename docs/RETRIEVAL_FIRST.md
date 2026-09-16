# Moringa PS Binder — V0.2 retrieval-first architecture

## The design rule

> **Retrieve when possible, infer when necessary, predict only when evidence is insufficient.**

The V1 tool answered every question with a sequence heuristic. V0.2 answers with the
best evidence it can actually obtain, and says so when that evidence is thin.

```
input: protein sequence  +  plastic surface  +  experimental conditions
        |
        v
1. EVIDENCE RETRIEVAL      what is this sequence, and does a structure or an
                           experiment already exist for it?
        |
        v
2. EVIDENCE EVALUATION     how good is what we found? identity, coverage,
                           resolution, pLDDT, condition match
        |
        v
3. MECHANISTIC ANALYSIS    exposed apolar patches, exposed aromatics, charge
                           compatibility, surface accessibility, H-bonding
        |
        v
4. JUDGEMENT               four separate layers + confidence + what is missing
```

## Retrieval order

Structures are used in this order, and each one carries a grade that feeds the final
confidence:

| Priority | Source | Grade | Stars |
|---|---|---|---|
| 1 | experimental PDB structure of this exact sequence | `exact_experimental` | 5 |
| 2 | AlphaFold DB model for the exact accession | `exact_predicted` | 4 |
| 3 | experimental structure of a close homolog (≥90% id, ≥85% coverage) | `homolog_experimental` | 4 |
| 4 | experimental structure of a usable homolog (≥30% id, ≥60% coverage) | `distant_homolog` | 3 |
| 5 | structure covering only part of the query (≥60% id, ≥15% coverage) | `partial_homolog` | 2 |
| 6 | short-fragment prediction | `fragment_predicted` | 2 |
| — | sequence only | `none` | 0 |

A partial match is reported rather than discarded, but the uncovered fraction is
listed as missing information and the exposure analysis is restricted to the matched
region. Nothing is silently extrapolated across a region with no coordinates.

## Experimental evidence outranks the model

Published observations are curated by hand in `data/published_observations.jsonl`.
There is no open API that returns machine-readable protein-on-plastic adsorption
measurements, and a bad text-mining extraction would be worse than none, so every
record must carry a citation and is rejected by the loader if it does not.

Each observation is matched on three independent axes — protein, surface, conditions —
with explicit tolerances. Only when all three match closely does the observation
override the mechanistic layers, and when it does the report says so:

```
DIRECT EXPERIMENTAL EVIDENCE (non_adsorbing): no detectable lysozyme adsorption
on the planar unfunctionalised PS film
```

The mechanistic layers are still printed underneath as supporting information. They
are never allowed to talk over a measurement.

## What the plastic layer does and does not do

Retrieved without needing the network, because these are chemistry facts:

- repeat unit, aromaticity, polarity, glass transition, density

Deliberately **not** filled from a database average, and reported as missing until
the user supplies them:

- zeta potential, surface charge density, oxidation/aging state, particle size,
  functionalisation

These depend on the specific product, buffer, pH and ionic strength. The lysozyme
example is exactly why: "plain planar PS film" and "sulfate-terminated PS particles"
are both called PS and behave in opposite ways.

## Endpoints used

| Purpose | Endpoint | Status |
|---|---|---|
| sequence → experimental structure | `search.rcsb.org/rcsbsearch/v2/query` (polymer-entity sequence search) | working |
| structure file | `files.rcsb.org/download/{id}.pdb` | working |
| entry metadata (method, resolution) | `data.rcsb.org/rest/v1/core/entry/{id}` | working |
| PDB FASTA header (protein name, organism) | `www.rcsb.org/fasta/entry/{id}` | working |
| name + organism → accession, family, PDB/AlphaFold xrefs | `rest.uniprot.org/uniprotkb/search` (TSV fields) | working |
| AlphaFold model + pLDDT | `alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v6.pdb` | working |
| UniProt sequence-similarity search | `rest.uniprot.org/blast/run` | **404 — not available** |

Because UniProt's sequence-similarity endpoint returns 404 and a bare sequence in
`query=` is treated as free text, identity is resolved *through the structure
search*: the best RCSB hit's FASTA header gives protein name and organism, and
UniProt is then queried by those. This is recorded in the output as
`"method": "uniprot name+organism search (sequence similarity endpoint unavailable)"`
so nobody mistakes it for a BLAST hit.

ColabFold/AlphaFold inference is **not** run locally. `new_prediction` is a declared
grade with no implementation behind it yet; the tool never claims to have predicted a
structure it did not produce.

## Caching and offline mode

Every HTTP response is cached under `cache/http/` keyed by a hash of method, URL, body
and Accept header, and the manifest records whether each response came from the cache.
`--offline` uses only cached and local data and never opens a socket. `--refresh`
re-fetches.

Retrieval is network-bound at roughly 10-15 s per protein on a cold cache and
effectively free afterwards. `--no-retrieval` uses local structures only.

## Experiments detected and reported for the reference cases

| Case | Retrieved identity | Structure | Grade | Final |
|---|---|---|---|---|
| `query_002` (lysozyme), plain PS film, pD 4.8, very low ionic strength | P00698 (Lysozyme C, *Gallus gallus*) | 193L, 1.33 Å | `exact_experimental` 5/5 | **Low**, decided by retrieved experiment |
| `query_002` (lysozyme), sulfate PS particles, pH 7, 10 mM phosphate | P00698 | 193L, 1.33 Å | `exact_experimental` 5/5 | **High**, decided by retrieved experiment |
| `query_001` (104 aa Moringa chitin-binding protein) | W5S3M0 (Moringa 2S albumin family) | 6S3F, 1.68 Å | `partial_homolog` 2/5 (73% id over 28% coverage) | **High**, confidence Low |

The same sequence therefore receives opposite answers from the same pipeline, because
the surface and the conditions differ. That is what V1 could not do.
