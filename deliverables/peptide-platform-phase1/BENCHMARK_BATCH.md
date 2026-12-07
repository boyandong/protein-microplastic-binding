# First benchmark training batch

Snapshot of the 15 benchmark-mapped directions. Nine directions have completed research benchmark runs. The original eight runs used 15 input files copied byte for byte after Git blob verification. The ninth used a locally reconstructed file as described below.

| ID | Source | State at snapshot | Test rows | AUROC |
| --- | --- | --- | ---: | ---: |
| F01 | UniDL4BioPep antibacterial | Trained and checked | 3,390 | 0.9782 |
| F02 | UniDL4BioPep antifungal | Trained and checked | 430 | 0.9871 |
| F03 | UniDL4BioPep antiviral activity class | Trained and checked | 1,246 | 0.8983 |
| F04 | UniDL4BioPep antiparasitic | Trained and checked | 78 | 0.8798 |
| F12 | UniDL4BioPep anticancer peptide class | Trained and checked | 344 | 0.7695 |
| F21 | UniDL4BioPep neuropeptide class | Trained and checked | 970 | 0.9353 |
| F23 | PepADMET non-fouling CSV | Trained and checked | 2,579 | 0.8921 |
| S01 | HemoPI2 binary hemolysis screen | Trained and checked | 384 | 0.7868 |

The benchmark labels are versioned independently of the PepBenchmark catalog. Negative labels retain their upstream benchmark meaning. The workbook trainer removes exact test overlaps and same-length Hamming-one training components joined to the test set where applicable. F04 retained 78 of 92 published test rows after input validation. The F23 source contains 17,185 rows, of which 4,284 exceed the first-pass length cap. The F23 splits are generated locally with grouped stratification. The S01 train/test source files include HC50 fields. This run uses only their binary labels.

Completed runs include normalized records, splits, three seed checkpoints, scaler, per-row predictions and report. The verifier recomputes the test metrics and checks artifact hashes and split alignment. This batch adds research artifacts to the model registry. It does not enable new production inference routes or claim cross-source validation.

F23 test average precision is 0.7079. The length-only baseline reaches AUROC 0.8063 on the same test split, compared with 0.8921 for the trained model. This comparison concerns the local grouped split.

## Follow-up on the seven additional directions

- F08 binding classification remains pending. The mouse PDZ paper reports 731 fluorescence-polarization-confirmed binders and 1,361 nonbinders in its main workbook. The workbook was located but did not download into the training workspace. The accessible Table S2 has 89 validation pairs, including 27 binders across only three distinct peptide names. One domain label has both binding and nonbinding records in the printed table. Keep S2 for validation because these counts make it a poor standalone training source. [Paper and supplementary files](https://link.springer.com/article/10.1186/1471-2105-11-357#Sec19)
- F08 affinity regression remains pending. The alternative PDBbind/MOAD table contains 75 Kd, five Ki, one Ka and one IC50 record. Its header says `Affinity (mM)`, but at least two checked values represent micromolar conversions, including `650 nM` rendered as `0.65` in the numeric column. Preserve the original affinity string and parse normalized values from the original units before use. The table provides peptide sequence and receptor chain identifiers. A paired model requires verified receptor sequences and a grouped evaluation split. [Source repository](https://github.com/GMdSilva/PeptideBindingDatabase)
- F20: completed a three-seed research run from all 548 ordered rows of the PepBenchData-50 antiaging file viewer at file commit 2c760ba. The reconstructed local CSV has 276 positive and 272 negative benchmark labels and is pinned by its local digest. We did not obtain the original bytes or use the official split. Local grouped split: 329 training, 109 validation and 110 test. Test AUROC 0.5463, average precision 0.5065, length-only AUROC 0.5479. The model remains research-only.
- S04: the verified AllerTOP v2 workbook has protein-level labels. The PepBenchmark peptide epitope benchmark is the intended source. The complete CSV did not reach the training workspace. Its sampled negatives should retain their benchmark provenance when ingested. [PepBenchData release directory](https://huggingface.co/datasets/jiahuizhang/PepBenchData/tree/main/PepBenchData-50/allergen) · [Benchmark appendix](https://openreview.net/pdf/23c31ce40d4570443557baaf832487db18873ce7.pdf)
- F17, F18, F22 and S05 remain in the catalog with no training run in this batch.

## Reproduce and check

Use the frozen PepBD source package on PYTHONPATH, the local verified encoder snapshot, and the dependencies in TRAINING.md. The two trainers accept the module ID and the folder of source inputs with the published artifact hashes.

```text
python train_workbook_benchmark.py --module F02 --data-dir datasets/batch_sources --encoder-dir <snapshot> --out runs/<new-run>
python train_csv_benchmark.py --module F23 --data-dir datasets/batch_sources --encoder-dir <snapshot> --out runs/<new-run>
python verify_batch_benchmarks.py
```
