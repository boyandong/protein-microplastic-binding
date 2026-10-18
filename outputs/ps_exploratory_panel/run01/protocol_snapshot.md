# PS-EXPLORATORY-PANEL-01 — frozen before new predictions, 2026-10-17

User authorised continuing exploratory recommendations. This work prepares a
small list; no peptide is experimentally measured, purchased or labelled negative.
Immediate scope is the supported12mer/noC-P simulation input region, not a silent
replacement of the eventual complete-protein goal.

Freeze config/generator/selector and all heads/scaler/encoder hashes before new
prediction. Use the100k training-budget endpoint already planned in the previous
learning curve, all3seeds averaged. This is a budget endpoint, not a winner chosen
from test outcomes.1k/10k heads are reported as sensitivity diagnostics only.
No fitting, seed selection, window selection, old literature or C0 rescoring.

Generate256distinct composition families, each with4random permutations of a12mer
over the18training-supported residues. Fixed RNG, at least5different residues,
maximum identical residue run3. These are engineering scope choices, not empirical
solubility/synthesis success guarantees. No optimisation of generators or repeated
candidate generation after scoring. Exclude any Hamming<=2 component containing
any old pilot/local learning record,exposed12mer or old case. Entire family eligible
only if all4permutations survive. Exact raw2Mlibrary overlap and foundation
pretraining novelty are not audited; no simulation targets are looked up.

Before inference, select2uniform-hash exploration slots from distinct eligible
families. Keep them irrespective of later scores. Select3priority candidates by
lowest100k ensemble PS score, requiring all3seed rankings within the pool's top
quartile, distinct composition families, and pairwise Hamming>=6. If there are
too few, preserve the shortfall, do not alter thresholds or generate again.
For the first2priorities, add the remaining same-composition permutation with
highest proxy score as a matched ordering control. The control is unmeasured;
never call it nonbinding. Lastly choose1unused family by maximal disagreement
between ESM and raw-composition ridge rank percentiles (ridge favors it, ESM ranks
it later). Report actual ranks, do not manufacture a categorical disagreement.

Planned panel8=3priorities+2paired permutations+2random exploration+1disagreement.
Same-composition pairs are related controls, not independent evidence. Full pool
scores, all seeds and smaller-model diagnostics are retained. Relative pool
percentile is not adsorption probability or a confidence interval. Primary ranking
uses PS only; no cross-material comparison of separately scaled scores.

Proposed chemical construct is the full unmodified12mer, free N-terminus/free
C-terminal carboxyl, standard L-residues; no FAM/fusion. These terminal choices
are not a verified match to the simulator's molecular charge setup. Keep this
unknown explicit and use the same construct for both members of each pair.
Future actual1umPS material/batch/surface/buffer/endpoints and analytical recovery
must be frozen before experiments. Current output is a hypothesis-generating
candidate list, not proof of screening savings or a commercial assay specification.

Independent checks replay all9heads,3ridge rankings and selector; verify permuted
compositions,pre-inference random slots,diversity/seed criteria,reference isolation,
singleton encoder features and all old model/raw/historical hashes. Save terse
human-readable cards and CSV/FASTA; explain actual observed candidate patterns in
chat, without replacing analysis with a long report. Preserve all prior results.
