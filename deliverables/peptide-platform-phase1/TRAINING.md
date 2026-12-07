# Platform training snapshot

The two trainers create separate run directories. The original F24 research archive and the frozen delivery package are read-only dependencies.

| Run | Data | Train / validation / test | Checkpoint rule |
| --- | --- | --- | --- |
| F24 simulation regression | Archived PepBD local-scale partitions and verified cached ESM-2 35M residue means | 10000 / 2000 / 4000 | Minimum validation MSE |
| F19 two binary endpoints | AnOxPePred p70 CSV from the original project, Git blob `5c8902044531fcd27f2ced7837f93d57110c56fd` | 843 / 281 / 280 | Minimum validation binary cross-entropy |

F24 compares three three-seed ensembles. Macro Spearman across materials is 0.7348 for the MLP, 0.7522 for the condition embedding and 0.7563 for FiLM. These are observed results on previously evaluated simulation partitions. The new heads are research artifacts, and the F24 delivery route still points to the frozen model.

F19 test AUROC is 0.8303 for free radical scavenging and 0.6989 for metal chelation. Restricting the test set to source-annotated rows yields 0.8038 and 0.6774. The test fold contains 105 generated negatives and shares 57 source references with the training or validation folds. The chelation endpoint has 11 test positives. Reported scores are uncalibrated. This is an AnOxPePred benchmark run, and the PepBenchmark antioxidant data is still pending ingestion.

## Reproduce

Use Python 3.11, NumPy, SciPy, PyTorch, safetensors and scikit-learn. F19 also uses Transformers and the frozen delivery package on `PYTHONPATH`. The verified runtime used PyTorch 2.14.0+cpu and Transformers 5.17.0.

```text
python train_f24.py --archive <legacy-run-directory> --out <new-f24-run-directory>
python train_f19.py --data <original-p70-csv> --encoder-dir <verified-esm-snapshot> --out <new-f19-run-directory>
python verify_training.py . <legacy-run-directory> <original-p70-csv> <verified-esm-snapshot>
```

The F24 archive path is `outputs/pepbd_local_scale/run01` in the original research checkout. Download the [original AnOxPePred CSV](https://github.com/TobiasHeOl/AnOxPePred/blob/master/Data/03_p70_AO_db.csv) without changing the line endings. The scripts verify source hashes, save scalers and safetensors, and write per-row predictions and run reports.

Checkpoint replays passed for all 15 fitted heads and covered 4000 F24 and 280 F19 test rows. A CPU smoke test also loaded the frozen F24 weights and ran the original encoder on two inputs.

## Additional research classifiers

| Module | Source and split | Test AUROC | Test average precision |
| --- | --- | --- | --- |
| F09 ACE activity | pLM4ACE cleaned workbook, grouped 612/204/204 split | 0.9024 | 0.8244 |
| F10 DPP-IV inhibition | UniDL4BioPep source test fold, 266 records | 0.9531 | 0.9548 |
| F15 anti-inflammatory peptide class | AIP-MDL source test fold, 1,049 records | 0.6748 | 0.5946 |

Each uses three seeds and minimum validation binary cross-entropy. None has an independent source holdout or calibrated scores. The F10 training pool excludes 3 exact test overlaps, 20 rows in test-connected near-sequence groups and 4 training identities with conflicting labels. F15 uses upstream benchmark labels, whose assay-level provenance is not provided by the FASTA files. F09 includes a separate 1,385-row extract of the workbook's original IC50 field and citations.

```text
python train_f09.py --data <pLM4ACE-workbook> --encoder-dir <snapshot> --out <new-F09-run>
python train_f10.py --train <DPPIV_train.xlsx> --test <DPPIV_test.xlsx> --encoder-dir <snapshot> --out <new-F10-run>
python train_f15.py --data-dir <AIP-files-directory> --encoder-dir <snapshot> --out <new-F15-run>
python verify_platform.py <snapshot> <source-files-directory>
```

The ingestion steps use openpyxl for the workbook formats and jsonschema for the normalized bundle. Verification expects the original ACE workbook as ace_source.xlsx, the two DPP-IV workbook names as published, and the four AIP-MDL FASTA files with the aip_ prefix. The training scripts verify Git blob identities.

## F09 ACE IC50 regression

The separate regression benchmark uses the `Before clean` sheet from pLM4ACE. The source publication documents conversion to micromolar. The source export retains all 1,385 records and citations, including 137 `No activity` entries. Two records have noncanonical sequence strings and remain in the source export. The normalized bundle preserves 136 `No activity` records as missing numeric IC50 with no reported bound. The regressor uses 1,247 exact numeric observations, including two observations for one identical sequence grouped together. Its targets are `log10(IC50 in micromolar)`. [Source paper](https://doi.org/10.1016/j.foodchem.2023.137162)

The grouped split keeps exact sequences, equal-length Hamming-one sequences of length five or greater, and matching reference strings together. The 735/244/268 train/validation/test split is within the curated dataset. The three-seed frozen ESM-2 + MLP ensemble gives test MAE 0.7351 and RMSE 0.9090 in log10 units, with Spearman 0.3531. The training-median baseline gives MAE 0.8033 and RMSE 0.9589. Performance remains specific to the curated numeric subset and the reported split. The model is registered for research.

```text
python train_f09_ic50.py --data <pLM4ACE-workbook> --encoder-dir <snapshot> --out <new-IC50-run>
```
