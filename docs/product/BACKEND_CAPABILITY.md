# Backend capability audit and priority correction — 2026-10-10

## User requirement

The system must use deep learning and have real customer utility. Frontend work is
secondary. The previous refactor delivered workflow and engineering checks, not the
required predictive backend. Preserve it as a baseline and integration shell.

## Verified current facts

- Customer dispatch imports `product.core`; recommendations use composition,
  estimated charge, evidence gates and customer constraints. No neural encoder or
  task-head checkpoint is loaded in this path.
- `compatibility()` reports `sequence_composition_heuristic` and
  `empirically_validated=False`.
- Diagnostic execution on `examples/customer_request.json`: original and reversed
  sequence both select PE/PS and have identical compatibility features. This
  demonstrates order-insensitive composition in that path; it is not a biological
  comparison or proof that every learned model would perform better.
- Default evidence bank has one qualitative lysozyme observation, reference rather
  than construct-resolved sequence, and no numeric outcome. It is not sufficient to
  fit and validate a cross-protein/cross-material adsorption model.
- Historical `embeddings.py` provides a frozen ESM/ProtT5 worker interface;
  `deepbranch.py` contains a small trainable MLP and explicit untrained states.
  Their existence does not establish a deployed customer predictor. Old runtime
  availability comments were not used to infer current device capabilities.
- A prospective panel interface exists but no independent customer panel has been
  run. Exact sequence/study withholding is implemented; homology-group holdouts and
  prospective outcome validation remain required.

## Current utility verdict

Workflow utility exists: structure inputs, explain missing properties, assemble a
test list, apply availability/cost constraints and export provenance. Scientific
predictive utility for new protein sequences is **not established**. Software test
counts do not measure adsorption prediction or customer experimental savings.

## Planned learned backend — not yet implemented or validated

Actual sequence -> fixed pretrained protein transformer -> learned interaction head
with polymer/particle properties, measured environment and missingness masks ->
material scores -> verified applicability/abstention -> customer scheduling.
Register actual weights and show that the learned output affects decisions. Reuse a
pretrained backbone; de novo network research is not the customer project goal.
A pretrained embedding alone is not a learned adsorption target.

Start with a modest task head and frozen backbone; choose model size and objective
after auditing label coverage. Output comparative scores first; no probability or
quantitative adsorption claim without matching measurements and calibration.
Missing zeta or ionic strength is not measured zero. Do not select a complex
architecture before establishing a usable dataset.

## Next executable gate

1. Curate public direct-adsorption records and accessible user experimental records,
   retaining endpoints, constructs, units, batches, material states and conditions.
   Report usable proteins, materials, independent studies, crossed comparisons and
   actual negatives; explicitly report unavailable fields.
2. Determine a supportable initial customer scope. If labels are inadequate, specify
   a targeted data-acquisition panel. Do not force training with simulated/corona
   labels or fabricated negatives.
3. Freeze study and sequence-homology splits and prospective comparisons before
   fitting. Train a real interaction head only on eligible labels; store model/data
   manifests. Check checkpoint inference and end-to-end decision influence.
4. Compare the learned model, composition rules, fixed material order and random
   expectations at identical budgets. Ablate the sequence representation. Assess
   useful hits, missed suitable materials, applicability/abstention and actual
   experimental/time/cost savings. Freeze customer acceptance thresholds before
   seeing test results; insufficient evidence is not a pass or a universal fail.
5. Request server resources only for a defined workload with estimated memory and
   compute. No training or server process was started in this audit.

Separate gates: **deep learning runs in the decision path**; **recommendations
produce independently demonstrated customer benefit**. One does not prove the other.
