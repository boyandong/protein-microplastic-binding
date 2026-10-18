# P1: one small PS LSTM vs ESM comparison — 2026-10-17

Latest user instruction supersedes the wider architecture-comparison proposal:
ONLY P1,one reasonable short-peptide LSTM against existing ESM approach. Stop after
this comparison regardless of winner. No2025generation algorithm,MCTS,architecture
search,extra material arms or empirical-reference rescoring. The matched-empirical
audit was superseded during numerical preflight; do not silently claim it completed.
The current100k main model has been physically frozen and stays unchanged.

MaterialPS only. From the original100k learning-run training indices take lowest
fixed independent SHA256 IDs10k PS records. Use original500PS validation and1000PS
test unchanged. The same sequence,duplicate-median target and component labels
enter both models. Frozen ESM encoder features already cached; fit feature mean/std
only on the P1training10k. Fit target mean/std on exactly that training set,common
to both models. Feature extraction uses no target labels. No test labels in fitting.

The published2026PS predictor code at PEESEgroup/DL-PBP-Design commit
3d6bf0d386ecf3a5f05324138bfb8d31ae16b49c uses18AA embedding32,stacked LSTM64/32/32,
linear1. Implement this reasonable architecture in local PyTorch; avoid installing
oldTensorFlow. This is architecture-based controlled reimplementation,not exact
published-number replication. PyTorch initializers/dual-bias parameterization and
common training/scaling differ from originalKeras/raw-target/randomsplit training.
No dropout in LSTM,as author source. ESM uses current InteractionHead18145trainable
parameters/material16/state32/dropout.1 withPSmaterial ID2,not a new model design.
Its head is trained afresh on exactly these10kPSrecords. Existing100k pooled main
heads have extra material-labelled data,so cannot be the equal-data comparator.

Both:Adam lr.001,decay0,batch128,max100epochs,patience15,min_delta.0001,MSE,
validation-only minimumMSE checkpoint;all3seeds0/1/2mean. Same per-seed minibatch
order across models,with a separate RNG from dropout/init. Six fits freeze before
test metrics. CPU4threads,identical runtime; report pretraining/cache cost separately
from task-head training and trainable versus total encoder parameters.

Primary is test Spearman deltaESM-LSTM. Report eachseed and ensemble,raw-unit RMSE,
R2 andtop10/50hits into lower target quartile with1e-6prediction ties fractional;
uniform-random expected counts and enrichment factor. Bootstrap original sampled
components2000times,paired,same rows. This conditional interval is not all research
uncertainty. Existing test already inspected; fullPS Hamming2graph connected.
It is a same-library controlled comparison,not a fresh blind/general-family or
real-adsorption validation. Do not compare publishedR2directly to ourSpearman.

Freeze config,runner,source architecture,sampled IDs,scalers,encoder/checkpoints
and old artifacts before training. Independent verify IDselection,membership,
direct neighbour isolation,train-only scalers,test poisoning,network/source mapping,
three heads per arm,val-selected checkpoint replay,all test predictions,metrics,
bootstrap and preservation. If LSTM wins/ties,report it and stop without rescue.
