# GitHub delivery — 2026-10-18

## Objective

Upload the current project to the user's GitHub, using the existing common-pose
and eeg-vigilance-reliability README structure as references. Destination:
`boyandong/protein-microplastic-binding`, initially private.

## Frozen decisions

- No fitting, new scoring, dataset upload to a compute server, or model selection.
- Keep all existing scientific conclusions and recorded negative results.
- README describes exploratory simulation learning and real-protein uncertainty;
  the customer rules UI is distinguished from the offline neural research tools.
- No new blanket licence. Raw third-party data, downloaded papers/source mirrors,
  runtimes, secrets, node_modules junctions and large embeddings are excluded.
- Local source files are not deleted. The unrelated pre-existing working change
  in `outputs/stage1f/b3/submissions/drive_status.json` is deliberately not staged.

## Verified state and scientific evidence

- Pre-delivery base commit: `81634e8479558281815554e804b85115612a35ef`.
- Initial current/history scan: no common GitHub/OpenAI credential or private-key
  patterns found (not a guarantee against every possible secret format).
- Frozen main model's five staged files match all `copied_files` SHA256 values in
  `outputs/esm_material_frozen/main_v1/manifest.json`.
- `.gitattributes` preserves original bytes, preventing line-ending conversions
  from breaking scientific manifests. Existing historical commits remain intact.
- README links resolve locally. No included file reaches GitHub's 100 MiB limit.
- Complete software suite attempted with `D:/python/python.exe`, `PYTHONPATH=src`:
  **742 passed, 41 failed, 13 subtests passed, 111.30 seconds**. Failed tests in
  test_homology_firewall, test_literature_b3, test_representations and
  test_stage1f_apparatus require unavailable `parasail` / `Bio`. No scientific
  code or frozen records were changed to make these checks pass.
- These software checks are distinct from adsorption validation. Current science
  is indexed by README and `outputs/paper_freeze/exploration_v2/`.

## Unknown / external runtime

The 41 dependency-blocked checks were not verified successfully in this runtime.
Historical source downloads/encoder caches must be reacquired separately on a new
machine. GitHub access, branch tracking and remote commit must be rechecked by the
next session; a local record does not establish current external runtime state.

## Next actions / Do NOT

Use the GitHub commit and manifest as the handover boundary. Decide separately
whether to make unpublished candidate results public. Do not overwrite frozen runs,
claim general adsorption accuracy, change the C0 candidate pool to improve its rank,
or upload local credentials/runtime caches. Later dependency setup should preserve
the BioPython version required by the historical configuration.

This completes a repository-delivery phase. For further paper writing or new
research decisions, prefer a fresh session named
`MORINGA-WRITING-20261018-PAPER`, using this file and SESSION_HANDOVER.md.
