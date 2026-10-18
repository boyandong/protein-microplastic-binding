# Customer refactor verification — 2026-10-08

## Verified engineering state

- Full suite: `python -B -m pytest tests -q -p no:cacheprovider` — **770 passed in 69.71 s**. Includes 42 customer cases for request validation, evidence boundaries, scheduling, exports, HTTP and prospective-panel handling.
- Historical snapshot: `python -B tools/customer_verify_snapshot.py` — **329 files unchanged**, baseline HEAD `81634e8479558281815554e804b85115612a35ef`. The user's pre-existing B3 status modification is included in that baseline.
- Original README content compared with `git show HEAD:README.md`; archived copy matches after normalising line endings.
- Built wheel: `outputs/customer_build/moringa_ps_binder-0.2.0-py3-none-any.whl`, SHA256 `4c7cb8685580abec740bf58cd09bfb8e0fc3a263421bcb373fcc2076192e8aba`.
- Wheel extracted to an isolated temporary directory; `python -B -S` recommendation loaded packaged resources, generated HTML/JSON/CSV and did not import NumPy. This checks package execution; it is not a clean-machine installation of every optional research dependency.
- Legacy `rank --help` still resolves. No legacy scientific experiment was rerun.
- Actual browser: example submission, four material cards, budget reduction, cost-based scheduling within the same support group, advanced settings and JSON download verified. Final example shortlist PE/PS is an unvalidated engineering tie, not measured adsorption superiority.
- Browser export parsed and copied to `outputs/customer_demo/browser_export.json`; screenshot `outputs/customer_demo/ui.jpg`; browser error log empty at verification.
- Local service restarted after final input validation changes; binds only `127.0.0.1:8765`.

## Verified source acquisition

Official Shikiya 2013 JATS XML archived under `data/customer_sources/`, 68,128 bytes, SHA256 `f95f9ded577f04d40bd390d2b6a0f97f6199af236d12cb0f9ffc7c3db79e489e`. Manifest retains the stable source URL and omits temporary redirect signature parameters. No graph values were converted into labels.

## Limits of this verification

Passing software tests and a functioning interface do not validate biological recommendations. The default bank has one qualitative adsorption record and three registered sources. No prospective customer panel has been run. The evaluation harness withholds exact sequences and same-study observations, but automated sequence-homology grouping is still a release prerequisite. The supplied panel template has no observations and cannot count as experimental evidence. Generic composition rules and salt thresholds are frozen engineering assumptions.
