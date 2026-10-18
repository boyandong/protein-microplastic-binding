# Reference expansion — 2026-10-17

The user authorises expanding reference-sequence experiments beyond one empirical
comparison. Freeze source tables,sequence mappings,all score views and this protocol
before any new reference prediction. Existing old5predictions are reused unchanged.
All models remain100k ESM3head mean; no refits,thresholds or query-driven selection.

Three additional primary studies supplement the previous Shikiya pair:

- Brzozowska thesis chapter2 (published2009),Table4 printedp34/PDFp44: uncoatedPS
plateau adsorbed mass/area for lysozyme,betaLG and BSA in NaCl and phosphate.
Concentrations are protein-specific15–75mg/L chosen for plateau; do not call this
equal-dose fraction/affinity. Exclude fibrinogen from sequence scoring because the
multichain assembly has not been reconstructed. Visual table review required.
- Nasir2015/PLOS Table2:7proteins x2surface chemistries. Ads means supported
adsorption; '-' is uncertain,not negative,as the authors explicitly warn. No AUROC,
accuracy or hit-rate against unknowns. Keep all14rows and constructive ambiguities.
- Assarsson2016/RSC Table2: direct ITC-derived coverage for HCAII vs HCAI at3pHs.
Table1:22available activity-model-derived coverage cells over3variants,4sizes,2pHs;
2missing cells and the114nm/pH8.2trendoutlier remain flagged. Never merge this
indirect endpoint with direct ITC or adsorption fraction. Visually check both tables.

Primary descriptive check: whether whole-sequence mean orders each ITC pair in the
same direction as reported mean coverage. Report all3pH repeats as ONE biological
contrast; error-range nonoverlap is a separate conservative diagnostic,not a formal
CI or independent hypothesis test. Secondary checks cover all activity-table and
plateau-table within-context pairs,with per-study and per-unique-contrast summaries.
No pooled30trial accuracy or binomial significance. Existing Shikiya mismatch stays.

Use official UniProt mature Chain boundaries. BetaLG material contains A/B; derive A
from annotated G80D/A134V canonical changes and report both. Sequence mapping for
HCAII's publishedC206S is not literalcurrentcanonical numbering: replace the unique
referenceCys withSer,retain numbering mismatch and WT sensitivity. trHCAII removes
first17mature residues from this reconstructed pseudoWT. No exact assay-construct
claim. Calbindin recombinant clone unresolved:WTreference scoring is diagnostic.
No sequence substitution is made after outcomes. PTMs/assemblies remain unmodelled.

Store all12mer windows,three seeds,whole and window features,scores and coverage.
OldC0 remains an exposed fragment,not a new blind case. Whole-protein outputs are
out-of-task-domain proxy diagnostics; no real adsorption probability or calibration.
The head has no pH/size/surface inputs; repeated conditions therefore have the same
model score. Mark real condition-dependent direction reversals when encountered.

Independent verification checks primary XML/PDF tables,official sequence mapping,
mutation/deletion construction,all windows,encoder singleton and checkpoint replay,
all direction computations,mixture bounds,missing/unknown handling,old score reuse,
protected artifacts and historical329files. No server/upload/deletion/deployment.
