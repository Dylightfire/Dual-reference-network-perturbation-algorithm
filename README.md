# GSE164416 classification

Counts, the hybrid network, and precomputed `[zH | zHd]` from the discovery cohort. This run reproduces the leave-one-out IGT classification in the paper.

## Run

```bash
pip install -r requirements.txt
python runner.py
```

From the parent directory, `python demo/runner.py` also works. Nested LOO takes about 25 minutes.

`runner.py` calls, in order:

1. `original_data/data_process.py`: htseq counts to CPM, genes with CPM > 1 in at least half of the samples, then `log2(CPM+1)` and the 8000 highest-variance genes.
2. `GGHF/data_preprocess.py`: keep labels 0/1/2 (ND/IGT/T2D), 98 donors, no scaling.
3. `GGHF/construct_hybrid_network.py`: crop expression to the 6000-node hybrid network in `GGHF/network/cor_network.csv`. Edges are not rebuilt.
4. `ml/classify_igt.py`: leave-one-out classification on 476 pattern genes (952 features) and 78 test donors.

## Features

`GGHF/calc_distance.py`, `GGHF/clac_ref_distance.py`, and `features/robust_z.py` are not called by `runner.py`. Neighborhood Wasserstein on the full cohort is slow, so `features/data/refnull_robustz_features.csv` is included already computed. The reference set is 10 ND and 10 T2D donors, seed 39.

The classifier uses IGT_peak, Progressive, and T2D_peak. The gene list is `features/data/pattern_genes.csv`. IGT is the positive class.

## Results

The script checks AUC and accuracy against the paper and exits with code 1 on a mismatch. Output is `ml/results/loo_metrics.csv`.

Nested LOO (Fig. 7a): HistGradientBoosting 0.955, XGBoost 0.920. Default settings: HistGradientBoosting 0.971 (Fig. 7b) and XGBoost 0.922 (Fig. 7g).

## Data

| File | Contents |
|---|---|
| `original_data/GSE164416_DP_htseq_counts.txt` | htseq counts |
| `original_data/label.xlsx` | donor labels |
| `GGHF/network/cor_network.csv` | hybrid network, 6000 nodes |
| `features/data/refnull_robustz_features.csv` | precomputed zH and zHd |
| `features/data/pattern_genes.csv` | 476 pattern genes |
