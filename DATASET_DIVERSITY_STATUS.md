# Dataset diversity status — completed baseline replication

The second public benchmark, UCI Statlog (Heart), has now been run using the user-supplied `heart.dat` file. The experiment contains 80 final-run rows: four methods × two Dirichlet partition regimes × ten seeds. Each alpha condition is analysed separately.

- Dataset: 270 instances, 13 source predictors, binary target.
- Preprocessing: categorical one-hot encoding (28 resulting inputs), train-only standardisation, stratified 80/20 split.
- Protocol: 10 clients, 50 rounds, 2 local epochs, SGD lr=0.03, ideal connectivity, zero dropout/noise.
- Methods: centralised, local-only, FedAvg, FedProx.
- Seeds: 0–9 for alpha 100 and alpha 0.1.
- Raw outputs, 95% CIs, paired tests, convergence records, and source dataset are in `heart_statlog_10seed/`.

The Heart benchmark is independent from the Breast Cancer benchmark and is not pooled with it. The Heart replication does not extend the broader dropout/connectivity/privacy experiments to this dataset. It is not clinical or rural-India validation. FedAvg and FedProx had identical reported global Macro-F1 across all matched seeds in both alpha regimes; no FedProx superiority claim is justified.
