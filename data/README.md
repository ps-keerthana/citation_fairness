# Data

`data/raw/ogbn_arxiv/` holds the official **ogbn-arxiv** files from the Open Graph Benchmark
(license: ODC-BY, https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv). They are included in this
repository so the notebook runs straight after cloning.

```
data/raw/ogbn_arxiv/
├── RELEASE_v1.txt
├── mapping/   labelidx2arxivcategeory.csv.gz, nodeidx2paperid.csv.gz
└── raw/       edge.csv.gz, node_year.csv.gz, node-label.csv.gz, node-feat.csv.gz
```

If these files are missing, see "Dataset" in the main README for the download commands.
