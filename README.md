# Is Citation Count Unfair to New Papers?

We measure age bias in citation rankings on the **ogbn-arxiv** citation graph (169,343 computer-science papers, 1,166,243 citations), test three time-aware fixes, and check whether citation links alone can recover research fields.

Everything lives in one notebook, [`main_walkthrough.ipynb`](main_walkthrough.ipynb). We wrote PageRank, HITS, the bias metrics, the three fixes and the evaluation from scratch on top of SciPy sparse matrices.

---

## Overview

A paper from 2012 has had years longer to collect citations than a paper from 2020, so a plain citation count favours old papers even when new ones are just as good. PageRank is often suggested as a smarter alternative, because a citation from an important paper should count for more.

This project asks three questions:

1. How strong is the age bias in citation rankings, and does PageRank make it better or worse?
2. Can a time-aware ranking be fairer? There is no "true importance" label, so how do we test that?
3. Can citation links alone (no text) find research fields such as vision, language and theory?

### The project at a glance

<p align="center">
  <img src="assets/architecture.png" width="800">
</p>

## Main findings

| Ranking | ρ vs year (0 = no age trend) | Top-1% parity of 2016-20 papers (1 = fair share) | Prediction of next 3 years, cutoff 2014 | Prediction of next 3 years, cutoff 2016 |
|---|---|---|---|---|
| Raw citations | -0.354 | 0.845 | 0.369 | 0.431 |
| PageRank | -0.494 | 0.128 | 0.316 | 0.359 |
| HITS authority | -0.134 | 1.012 | 0.358 | 0.449 |
| Velocity (cites per year) | -0.156 | 1.105 | 0.390 | 0.458 |
| **Method A** (percentile within own year) | +0.009 | 0.994 | 0.415 | **0.487** |
| Method B (recency PageRank, τ = 12) | -0.049 | 0.168 | 0.357 | 0.414 |
| Method C (age-gap discount, λ = 1) | -0.188 | 1.216 | 0.359 | 0.434 |
| Method C-PR (age-gap discount + PageRank, λ = 1) | -0.407 | 0.297 | 0.331 | 0.367 |

The first two number columns are measured on the full graph. The last two are Spearman correlations with the citations each paper receives in the following three years, for the three most recent publication years at the cutoff (n = 23,724 and n = 37,528 papers). All values come from `results/tables/`.

- Raw counts are biased against the newest papers. **PageRank is worse**, because references point backwards in time and the score flows to old papers.
- **Method A is the most useful fix** when papers of different ages are mixed: the age trend disappears and it predicts the future better than raw counts at both cutoffs (+0.046 and +0.056, bootstrap intervals above 0).
- **No fix wins everywhere.** For a single publication year, Methods A and velocity tie with raw counts by construction. The PageRank-based fixes (B and C-PR) predict worse than plain counting.
- **A ranking with ρ ≈ 0 is not necessarily fair.** Method B has ρ = -0.049, but its top 1% is still old-heavy (parity 0.17). That is why we use two bias measures.
- Citation links alone recover research fields (NMI ≈ 0.37 against the 40 official subjects). The 128-number text features do worse (≈ 0.23) and add almost nothing when combined with citations.

## How it works

1. **Data.** OGB's raw CSV files are loaded and stored as a sparse matrix `A` where `A[i, j] = 1` if paper *i* cites paper *j*.
2. **Bias measurement.** Every ranking is scored with the same two numbers (defined below).
3. **Baselines and fixes.** Raw counts, PageRank, HITS and velocity are compared with Methods A, B, C and C-PR.
4. **Evaluation without labels.** We rebuild the graph as it was at the end of 2014, 2015 and 2016, compute each ranking from that snapshot only, and check it against the citations that actually arrived in the next three years. Eight famous papers act as a second check.
5. **Communities.** We cluster a spectral embedding of the citation graph and compare the groups with the official subject labels.

## Technologies

Python 3.10+ (tested on 3.12), NumPy, SciPy (sparse matrices, `svds`, `eigsh`), pandas, scikit-learn (k-means++, Gaussian mixtures, gradient boosting, NMI/ARI), NetworkX (only to cross-check our PageRank), Matplotlib, Jupyter. Optional: `python-igraph` and `leidenalg` for a Leiden baseline.

## Project structure

```
main_walkthrough.ipynb     the whole project: code, short explanations, plots
requirements.txt           Python packages (includes JupyterLab)
requirements-optional.txt  python-igraph and leidenalg, for the optional Leiden baseline
LICENSE                    MIT license for the code and text
assets/                    images used in this README
data/raw/ogbn_arxiv/       official OGB files (see "Dataset")
results/figures/           all 15 plots, written by the notebook
results/tables/            all 19 tables (CSV), written by the notebook
results/cache/             spectral eigenvectors and cluster assignments (slow to compute)
proposal/                  the original project proposal (PDF)
report/                    project report (PDF), build_report.py (rebuilds the PDF from results/tables), project slides (PPTX)
```

## Implementation details

### Measuring bias
- **ρ vs year:** Spearman correlation between a ranking score and the publication year. 0 means no age trend, negative means old papers score higher. Shuffling the years 200 times gives a chance level of about ±0.005.
- **Top-1% parity:** the share of the top 1% of papers that comes from 2016-20, divided by the share of all papers from 2016-20. 1 means a proportional share. This assumes paper quality is about the same in every year, which is a simplification.
- Ties (many papers have 0 citations) are broken with one fixed random jitter, identical for every method.

### PageRank and HITS
- **PageRank** uses power iteration on a sparse transition matrix with `p_new = d · (Pᵀp + m·v) + (1 − d)·v`, where `m` is the score held by papers with no references and `v` is the jump distribution. It stops when the L1 change drops below 1e-10 (113 iterations at d = 0.85 on the full graph). On a 5,000-paper subgraph it matches `networkx.pagerank` to about 3e-9 and returns the same top 100. We need a custom `v` for Method B, which is why we do not simply call NetworkX.
- **HITS** takes the top singular vectors of `A` with `scipy.sparse.linalg.svds`, and is cross-checked against the textbook power iteration (rank agreement 0.997 for authorities, 0.9997 for hubs).
- The damping factor barely changes the age bias (ρ from -0.484 to -0.498 for d between 0.5 and 0.99).

### The three fixes (plus velocity)
- **Method A:** score = percentile of the paper among papers of its own year.
- **Method B:** PageRank where random jumps land on a paper with probability proportional to `exp(-age / τ)`.
- **Method C:** each citation is weighted by `exp(-λ · |year_citing − year_cited|)`, then counted. **Method C-PR** runs PageRank on the same weighted graph.
- **Velocity:** citations / (age + 1).

### Choosing τ and λ
We chose both on snapshots at the end of 2009-2012 only; the test cutoffs (2014-2016) are never used.
1. Bias loss = `|ρ vs year| + |ln(parity of the last five years)|`.
2. Keep only settings whose prediction is at most 0.01 worse than raw counts.
3. Take the lowest loss; anything within one standard error counts as a tie.
4. Among ties, take the weakest correction.

This gives **τ = 12** and **λ = 1**. The accuracy limit matters: 0.005 would give τ = 5, λ = 0.25 and 0.02 would give τ = 20, λ = 2. For Method C-PR no λ passes the accuracy limit (best is -0.030), so we report it but do not recommend it.

### Leakage-free evaluation
`snapshot(cutoff)` keeps only papers and citations up to the cutoff year and renumbers the graph. A check on `snapshot(2010)` confirms that no later paper or citation gets in. The target is the number of citations a paper receives from papers published in the next three years. The metrics are Spearman correlation, Recall@K and NDCG@K (K = 100, 500, 1000), with 1,000 paired bootstrap resamples to get 95% intervals, including an interval for the difference to raw counts.

### Learned ranker (extension)
As an extra experiment, we train a `HistGradientBoostingRegressor` on 11 features (log citations, log references, age, PageRank, HITS, velocity, citations in the last 1 and 2 years, and the scores of Methods A, B and C). It is trained at `cutoff − 3` and applied at `cutoff`, so it never sees its own answer. We keep it separate from the other methods because it needs training.

### Communities
We ignore citation direction. The embedding uses the top 40 non-trivial eigenvectors of `D^(-1/2) A D^(-1/2)` (Lanczos via `eigsh`), with each paper's vector scaled to length 1. Clustering uses k-means++ (k = 40, three seeds), a diagonal-covariance Gaussian mixture and, optionally, Leiden. We measure quality with NMI, ARI and purity against the 40 official subjects and with conductance, which needs no labels. Text features are standardised and joined to the embedding with a weight `w` on citations.

## Experiments and results

### 1. The bias is real, and it sits at the newest papers
<p align="center">
  <img src="assets/fig02_citations_by_year.png" width="800">
</p>

The left plot shows average citations by publication year. Papers from 2008-2012 average about 7. The average drops to 5.2 for 2018, 1.6 for 2019 and 0.3 for 2020. The peak around 2014 comes from the deep-learning boom. So the bias is not a smooth slope; it is concentrated in the last few years. For papers up to 2016 only, ρ is about -0.04, against -0.354 over all papers.

### 2. Where the top 1% comes from
<p align="center">
  <img src="assets/fig06_top1pct_by_method.png" width="800">
</p>

Grey bars are each period's share of all papers (the fair share). Coloured bars are its share of the top 1%. Under PageRank, 2016-20 papers (69% of the data) make up only 8.8% of the top 1%, while papers from 2010 or earlier take 44.8% (raw counts: 7.0%). Method B also has an old-heavy top 1% (39.4% from 2010 or earlier) despite its ρ near 0. Method C goes the other way and over-represents recent papers.

### 3. Can each ranking predict the future?
<p align="center">
  <img src="assets/fig08_temporal_prediction.png" width="800">
</p>

Each dot is a method and the bar is its 95% bootstrap interval; the dashed line is raw counts. In the bottom row (the last three publication years), Method A and velocity sit to the right of the dashed line, while PageRank, Method B and Method C-PR sit clearly to the left. In the top row (a single publication year), Methods A and velocity coincide with raw counts, because dividing every paper of one year by the same number does not change their order.

The learned ranker has the highest Spearman (0.529 for the newest cohort and 0.582 for recent cohorts at cutoff 2016), but its recall at the very top is not better: at cutoff 2016, Recall@100 on recent cohorts is 0.22, against 0.43 for raw counts.

### 4. Age-neutral is not the same as accurate
<p align="center">
  <img src="assets/fig09_fairness_accuracy_tradeoff.png" width="800">
</p>
Each dot is a ranking, averaged over cutoffs 2014 and 2016. The x-axis is its age bias at the cutoff and the y-axis is how well it predicts the newest papers. Grey dots are other τ and λ settings. The best predictor (the learned ranker) has a clearly positive ρ vs year (about +0.37), and the methods closest to 0 (Methods A and B) do not beat raw counts on the newest papers. Reducing age bias and predicting well are different goals.

### 5. Famous papers as a second check
<p align="center">
  <img src="assets/fig10_landmark_ranks.png" width="800">
</p>

We located eight well-known papers (Adam, VGGNet, GoogLeNet, Bahdanau attention, ResNet, Batch Normalization, Transformer, BERT) in the data through OGB's MAG id mapping, and the notebook checks that expected citation links exist, for example BERT citing the Transformer. We do not use them for tuning. Raw counts put all eight in the top 20. PageRank pushes the Transformer to rank 159 and BERT to rank 236. Method C with λ = 1 keeps all eight in the top 40 (Adam is 9th). Method A puts them between ranks 18 and 82. A strong discount hurts: with λ = 4, Adam falls from rank 1 to rank 3,312, because the late citations a classic paper collects are erased.

### 6. Citations, text, or both?
<p align="center">
  <img src="assets/fig15_graph_vs_text.png" width="1000">
</p>

Left: NMI against the official subjects (higher is better). Middle: conductance, the share of a group's links that leave the group (lower is tighter). Right: NMI as the weight on citations goes from 0 (text only) to 1 (citations only).

| Features | k-means++ NMI | GMM NMI |
|---|---|---|
| Citations only | 0.373 | 0.374 |
| Text only | 0.229 | 0.230 |
| Citations + text (w = 0.5) | 0.367 | 0.385 |

A random split scores NMI 0.002. The k-means result is stable over three seeds (±0.001) and changes little for k from 10 to 60 (0.34-0.38) or for 8 to 64 embedding dimensions (0.35-0.37). Some points to read with care:
- k-means puts 43% of all papers into one giant cluster (mostly recent, only 35% `cs.cv`), which makes its link-weighted conductance (0.11) look better than it is. The GMM clusters are balanced (largest 16%, the same as the official subjects) and have link-weighted conductance 0.31 against 0.35 for the official subjects.
- Leiden at resolution 1 finds 133 groups with NMI 0.40, but more groups naturally give a higher NMI.
- The sweep with one k-means start reaches about 0.41 for w ≥ 0.8, so text adds almost nothing.
- GMM membership entropy has a modest positive correlation (ρ = 0.248) with the share of a paper's citation neighbours that are in another subject: 43.6% for the 10% most mixed papers against 28.8% for the less-mixed half.

### HITS
The top five authorities are ResNet, Adam, VGGNet, Batch Normalization and GoogLeNet. The top hubs are recent papers with a median of 118 references (the median paper has 4) and few citations, which looks like survey-style papers; OGB has no titles, so we cannot confirm this. HITS shows a small age bias (ρ = -0.134) only because it puts almost all its weight on one tightly connected area and gives nearly every other paper a score close to zero. It cannot rank the whole collection.

## Limitations

- We only see citations inside ogbn-arxiv. Papers from 2019-2020 have barely had time to be cited.
- Future citations are a proxy for importance, not importance itself.
- Top-1% parity assumes equal quality in every year.
- τ and λ come from a bias-loss rule with an accuracy limit; a different limit gives different values.
- Why PageRank predicts worse is explained by the numbers (at cutoff 2016, 66.5% of that year's papers have no citation yet, and PageRank's top 1% has only 4.9% from the last three years against 34.1% for raw counts), but this is an explanation that fits, not a proof.
- Official subject labels overlap, so NMI ≈ 0.4 means moderate agreement with a rough guide, not that 60% of papers are misplaced.
- ogbn-arxiv has no titles, so the top-paper tables only show year, citations, references and subject.
- The learned ranker is an extension, tested at three cutoffs only.

## Future improvements

These are ideas and are **not** implemented:
- Normalise within subject and year, so that fields with different citation habits are compared fairly.
- Run the same analysis on a dataset with titles, so top papers can be read and checked by hand.
- Test more cutoffs and longer prediction windows.
- Combine Method A with the learned ranker, or tune the learned ranker for top-of-list recall.

## Installation and setup

```bash
git clone <your-repo-url>
cd <your-repo-folder>

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # includes JupyterLab

# optional: Leiden baseline in section 8 (skipped automatically if missing)
pip install -r requirements-optional.txt
```

### Dataset
The data is **ogbn-arxiv** from the [Open Graph Benchmark](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv) (ODC-BY license). The files are already included in `data/raw/ogbn_arxiv/`. If they are missing from your copy, download them into that exact layout:

```bash
mkdir -p data/raw
wget https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip
unzip arxiv.zip -d data/raw
mv data/raw/arxiv data/raw/ogbn_arxiv
```

The notebook needs `raw/edge.csv.gz`, `raw/node_year.csv.gz`, `raw/node-label.csv.gz`, `raw/node-feat.csv.gz` and the two files in `mapping/`. It checks that the graph has 169,343 nodes and 1,166,243 edges and stops with an error if not.

## How to run

**Interactive:**
```bash
jupyter lab main_walkthrough.ipynb
```
Then click **Run All**. You can also open the notebook in VS Code or upload the project to Colab.

**From the command line:**
```bash
jupyter nbconvert --to notebook --execute main_walkthrough.ipynb --output executed.ipynb
```

- With `results/cache/` present, a full run takes about 2 to 3 minutes on a single CPU with 3 GB of RAM.
- Without the cache, set `RECOMPUTE = True` in the settings cell; the spectral embedding and cluster fits are then recomputed, which takes about 25 minutes.
- Every run **deletes and rewrites** `results/figures/*.png` and `results/tables/*.csv`. The images in `assets/` are copies, so this README keeps working.
- A re-run reproduces the saved tables exactly, apart from the wall-clock `seconds` column in `pagerank_damping_sweep.csv`.

## References

- Brin, S. and Page, L. (1998). The anatomy of a large-scale hypertextual web search engine. (PageRank)
- Kleinberg, J. (1999). Authoritative sources in a hyperlinked environment. *JACM*. (HITS)
- Walker, D. et al. (2007). Ranking scientific publications using a model of network traffic. (CiteRank, random jumps towards recent papers; Method B is in the same spirit)
- Radicchi, F. et al. (2008). Universality of citation distributions. *PNAS*. (rescaling citations by publication year; Method A is in the same spirit)
- Ng, A., Jordan, M. and Weiss, Y. (2001). On spectral clustering: analysis and an algorithm.
- von Luxburg, U. (2007). A tutorial on spectral clustering. *Statistics and Computing*.
- Leskovec, J. et al. (2009). Community structure in large networks: natural cluster sizes and the absence of large well-defined clusters. *Internet Mathematics*. (conductance)
- Hu, W. et al. (2020). Open Graph Benchmark: datasets for machine learning on graphs. *NeurIPS*.
- Wang, K. et al. (2020). Microsoft Academic Graph: when experts are not enough. *Quantitative Science Studies*.

## License

The code and text are released under the [MIT License](LICENSE). The ogbn-arxiv data keeps its own ODC-BY license from the Open Graph Benchmark.

Course project for Introduction to Data Science.
