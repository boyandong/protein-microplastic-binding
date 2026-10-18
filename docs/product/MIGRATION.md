# Customer product migration — 2026-10-08

## Mandate and baseline

User mandate: actual protein sequence + simple conditions -> a useful customer
material testing shortlist. Implementation and public data discovery are authorised.
Baseline HEAD: 81634e8479558281815554e804b85115612a35ef. The pre-existing change to
outputs/stage1f/b3/submissions/drive_status.json is preserved.

## Architecture

psbinder.product uses packaged resources and makes no runtime web calls. Dispatch
routes customer commands without old NumPy/deep-learning imports; old commands retain
their handlers. Customer outputs go to outputs/customer*. The old README is copied
verbatim to docs/history/README_V3.md. No neural training, Gate P3, PM-1 rerun or B3
submission occurs. Product implementation needs no server.

## Known historical issues, preserved and excluded from product labels

1. pmtask.load_ps_corona_tensor applies log2 to already-log2 workbook values. PM-0's
   secondary PS-corona variance/noise interpretations require review. Product reads
   none of those statistics; Stage 1 uses a separate loader.
2. stage1f_gate_p2 overwrites the first stability comparison key. Archived arm values
   give +0.01832/-0.00732; rule E still holds and INCONCLUSIVE is unchanged. Missing
   bootstrap intervals are not reconstructed.
3. PM1_RESULTS.md says 21 complete proteins contribute ~80% of cells; 147/661 = 22.24%.
   The prose is not a product evidence weight.
4. Legacy preset lookup can transfer film values to particles. Product never invokes
   it or converts ζ potential into true surface charge.
5. Old published observations declare unreviewed provenance. Product imports none by
   default. BAD within-series percentiles are excluded as concentration proxies.

## Customer behavior and release status

Evidence and compatibility remain separate. Scheduling uses availability and optional
relative cost within a support group. Materials may tie. Unknown is never negative
evidence. Customer tests are not selected just to discover a research mechanism.

Local working prototype; empirical validity pending. Prospective multi-protein and
multi-material tests must freeze endpoint, readout threshold, budget and baselines.
One candidate's success or a polished UI is not validation of the sequence-input tool.
