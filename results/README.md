# Results

Made by `main_walkthrough.ipynb`. Every run deletes the old files here and writes new ones.

- `figures/` - all plots (PNG)
- `tables/` - all tables (CSV)
- `cache/` - slow-to-compute objects (spectral embedding, cluster assignments). They do not depend on `τ` or `λ`.

Main tables
- `age_bias_all_methods_full_graph.csv` - age bias of every ranking
- `tuning_validation.csv` - how `τ` and `λ` were chosen (years 2009-2012)
- `temporal_prediction_main.csv` - prediction of the next 3 years (cutoffs 2014-2016)
- `landmark_ranks.csv` - rank of 8 famous papers
- `adam_rank_by_lambda.csv` - rank of Adam for each `λ`
- `clustering_summary_graph.csv` - clustering scores
