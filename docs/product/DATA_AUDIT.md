# Product evidence and data discovery

Reviewed: 2026-10-08. Resource hashes are included in every report.

| Primary source | Verified content | Product use |
|---|---|---|
| Shikiya 2013, DOI 10.1371/journal.pone.0070762 | Purified proteins, 2 μm PS; Results identify terminal sulfate groups; phosphate pH 7, 25°C, 1 h; supernatant A280 | One qualitative lysozyme record; surface mismatch preserved; no graph-derived value |
| Wieland 2024, DOI 10.1038/s41467-024-45281-4 | Nominally identical PS beads differ in ζ potential across suppliers | Material-provenance boundary, not an adsorption label |
| PMID 31021510, 2019 monolayer corona paper | Tf/HSA on PS nanoparticles up to 100 nm with different chemistry | Background index only, no numerical label |

PLOS: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0070762 (CC BY).
The paper specifies commercial lysozyme but not a construct FASTA; the reference
sequence does not prove experimental construct identity. Buffer molarity is not
total ionic strength. No missing condition has been invented.
`tools/customer_sources.py --fetch` archives official JATS XML with hash and date;
archival is not numeric graph extraction.

## Existing datasets kept outside product evidence

- BAD 2.0: flat interfaces, 18 reference protein identities; not 1 μm particles.
- PSBinder: selected peptides plus constructed weak negatives.
- PepBD: simulated scores; per-polymer panels are not one crossed peptide library.
- PS/PLA corona: competitive, processed-matrix endpoints, not pure-protein adsorption.
- PXD061584: batch/material confound; PM-1 outputs are not new product labels.
- LESA: processed protein–polymer labels missing from the local deposit.
- User wet experiments are outside this repository registry. Absence here does not
  mean no experiments were done. User confirmations and raw records outrank old
  assistant/third-party descriptions.

## Gaps

No curated direct C0HKC5 adsorption observation exists for the requested panel.
The default bank has one qualitative record, not a multi-material training set.
New observations need actual sequence, batch/material state, conditions, endpoint,
method, controls, units, source, review and independent-study identity.
No polymer name supplies a measured particle charge, contact angle or ageing state.
