# Peptide Function Analyzer

The catalog contains 24 function modules and 5 safety modules. The local webpage and CLI resolve available models and report per-module status. The training runs and artifact verification procedures are in TRAINING.md.

## Import and check data

```text
python check_pepbenchmark.py <local-dataset-root>
python ingest_f19.py --data <original-p70-csv> --out <new-output-directory>
```

The PepBenchmark check reports 35 entries and hashes locally present files. File discovery, release validation and assay ingestion have separate states. The included AnOxPePred import has 1,404 unique sequences, 2,808 binary observations and the original 843/281/280 train/validation/test partition. It preserves the two distinct endpoints, upstream labels, available citation text and provenance for generated negatives. Benchmark rows do not supply detailed assay conditions.

## Run the analyzer

On the configured Windows workstation, double-click `start_analyzer.cmd`.
The launcher uses the existing local inference environment and the frozen
ESM snapshot. Keep the launcher window open during use. From PowerShell,
`./start_analyzer.ps1` also accepts `-EncoderDir`, `-PythonExe`, and `-Port`.
The launcher opens the system browser once the server binds a local port.
If the browser does not open automatically, copy the address printed in the
launcher window into Chrome or Edge. The default is http://127.0.0.1:8766.

```text
python analyze.py AEKLLYYKAWKL --material PS --encoder-dir <verified-esm-snapshot>
python analyze.py AHK --module F19 --encoder-dir <verified-esm-snapshot>
python serve_analyzer.py --encoder-dir <verified-esm-snapshot> --port 8766
```

Use Python 3.11 with PyYAML plus the inference dependencies in TRAINING.md. The data importer also requires jsonschema. Put the source directory of the frozen Moringa-PepBD delivery package on PYTHONPATH. The encoder path is the original ESM-2 snapshot with the five files identified in the frozen manifest. Without an encoder path, the CLI can report status and matching F19 evidence without scoring.

The webpage lists the 13 available directions. The F01, F02, F03, F04, F09,
F10, F12, F15, F19, F21, F23 and S01 routes reuse the trained scalers and the
three saved classifiers per endpoint. F19 provides two scores. Each request
computes the frozen encoder representation once and reports applicability,
endpoint-level test metrics, and exact benchmark matches where indexed.
Classification scores are uncalibrated. F24 uses the frozen 100K PS route and
returns a simulation proxy for a canonical 12-mer without C or P. Lower
values are more favorable within PS. The 10K head comparison evaluates
separate research models. The catalog still records directions outside the
13 active routes.

The HTTP endpoints are GET /api/modules and POST /api/analyze. The former
returns the full catalog and the active-route metadata. The JSON analysis
request takes a canonical sequence, an optional list of module IDs and an
optional material. The service listens on loopback. The webpage supplies PS
when F24 is selected and can export the analysis JSON.
