# Hypergraph neural networks for NSL-KDD intrusion detection

A study of how the *construction* of a hypergraph, rather than the choice of
network on top of it, governs intrusion-detection accuracy on NSL-KDD. Five
construction strategies are implemented behind a common interface and compared
under a fixed model, fixed seeds, and a fixed evaluation protocol, against a
structure-free MLP and a graph-convolutional baseline.

## Why the construction is the experiment

A hypergraph lets a single edge join any number of records, which is a natural
fit for network traffic: a flood of connections sharing a service, a cluster of
flows with similar byte profiles, or a neighbourhood in feature space are all
groups that an ordinary pairwise graph can only approximate. But nothing about
the data dictates *which* groups become hyperedges. That decision is the modeling
choice this project isolates and measures, so it is exposed as a first-class
argument (`--strategy`) rather than buried in preprocessing.

## What was wrong before, and what changed

The original notebook reported 85.7% training accuracy and 20.7% on test. The
gap was not overfitting. Labels were encoded with `pd.factorize` applied
independently to the train and test frames; because factorize assigns integers
in order of first appearance, the same code denoted different attacks in each
split, and the model was scored against a labelling it had never seen. Encoding
the labels once, through a shared mapping into five categories, raises test
accuracy to about 77% with no change to the model. The remaining sections
explain why 77%, and not higher, is the honest number on this benchmark.

## Layout

```
hgnn-nsl-kdd/
├── data/            KDDTrain+.txt, KDDTest+.txt (gitignored), plus a source note
├── src/
│   ├── data.py        loading, the shared label encoder, preprocessing
│   ├── hypergraph.py  the five construction strategies and their registry
│   ├── model.py       HypergraphConv and the residual DeepHGNN
│   └── baselines.py   MLP and a kNN-graph GCN
├── train.py         command-line training, multi-seed, CSV logging
├── scripts/
│   └── make_table.py  regenerate the results table below from the CSV
├── notebooks/
│   └── analysis.ipynb structure statistics, a hypergraph drawing, results, confusion matrix
└── results/         results.csv (gitignored)
```

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Place `KDDTrain+.txt` and `KDDTest+.txt` under `data/` (see `data/README.md` for
the source). There is no GPU requirement; the full-batch training runs on CPU.

## Usage

```bash
# One configuration, three seeds
python train.py --strategy knn --model hgnn --seeds 0 1 2

# Every strategy and both baselines, logged to results/results.csv
python train.py --sweep --seeds 0 1 2

# The same-distribution protocol (see "Two protocols" below)
python train.py --strategy combined --protocol merged
```

Each run appends a row to `results/results.csv`; `python scripts/make_table.py`
turns that file into the Markdown table below.

## The five construction strategies

| Strategy | Hyperedges |
|---|---|
| `categorical` | one edge per distinct protocol, service, and flag value |
| `binned` | the above, plus quantile bins of the heavy-tailed byte and count columns |
| `kmeans` | the above, plus one edge per KMeans cluster in feature space |
| `knn` | one edge per record holding its *k* nearest neighbours (Feng et al., 2019) |
| `combined` | the union of all of the above |

Every strategy learns whatever it needs (quantile boundaries, centroids) from the
training records only and applies it unchanged to validation and test, so the
construction never sees test statistics.

## Results

Official split, five categories, mean over seeds 0–2. Regenerate with
`python scripts/make_table.py`.

| Model | Construction | Test acc | Test acc (±) | Test macro-F1 | Train acc |
|---|---|---:|---:|---:|---:|
| MLP | none | 77.50 | ±0.70 | 53.03 | 99.76 |
| GCN | knn-graph | 73.58 | ±0.57 | 48.63 | 99.40 |
| HGNN | knn | 76.81 | ±0.37 | 51.79 | 99.56 |
| HGNN | combined | 75.91 | ±0.24 | 54.24 | 99.53 |
| HGNN | categorical | 60.46 | ±4.06 | 32.70 | 93.32 |
| HGNN | kmeans | 45.34 | ±1.16 | 20.71 | 97.13 |
| HGNN | binned | 43.11 | ±0.05 | 12.23 | 95.55 |

Two things stand out, and the second qualifies the first.

The construction dominates the result, and the deciding factor is hyperedge size.
The strategies built from a few dozen very large hyperedges (`categorical`,
`binned`, `kmeans`, whose edges each span from a thousand to forty thousand
records) collapse to 43–60% test accuracy, at or below the structure-free MLP.
Symmetric-normalized message passing averages features across every member of an
edge, so an edge covering a third of the data smooths away the very distinctions
the classifier needs. `binned` and `kmeans` are worse than `categorical` despite
containing it, because the byte-quantile and cluster edges they add are precisely
the largest ones. Only `knn`, whose edges hold a record and its fifteen nearest
neighbours, keeps message passing local, and it is the sole hypergraph variant
that stays competitive.

Structure, however, earns little on this split even at its best. The strongest
hypergraph (`knn`, 76.8%) does not beat the plain MLP (77.5%), and the only place
extra structure clearly helps is macro-F1, where `combined` reaches 54.2% by
recovering a few more minority-class predictions. This is consistent with the
per-class breakdown below: the official-split ceiling is set by a distribution
shift in the R2L and U2R classes, which no amount of graph structure over the
training manifold can reach.

### Where the accuracy goes

The aggregate number hides a sharp split by attack category. Per-class test
performance for the HGNN on the official split:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| normal | 0.68 | 0.93 | 0.78 | 9,711 |
| dos | 0.96 | 0.85 | 0.90 | 7,460 |
| probe | 0.71 | 0.65 | 0.68 | 2,421 |
| r2l | 0.86 | 0.13 | 0.22 | 2,885 |
| u2r | 0.00 | 0.00 | 0.00 | 67 |

Denial-of-service and normal traffic are recognized well. The overall ceiling is
set almost entirely by the remote-to-local and user-to-root classes. Their
precision is not the problem: when the model does predict R2L it is right 86% of
the time. Recall is, because KDDTest+ populates these classes with attack
variants absent from training, and those variants resemble ordinary traffic.
This is a deliberate feature of NSL-KDD, meant to test generalization to novel
attacks, and no amount of regularization moves it (four regularization settings
in the tuning sweep all landed within a point of one another).

### Two protocols

| Protocol | Train / test source | HGNN test accuracy |
|---|---|---:|
| `official` | KDDTrain+ for train, KDDTest+ for test (novel attacks) | ~77% |
| `merged` | both files concatenated, then a stratified split | ~98% |

The `official` protocol is the honest benchmark and the default. The `merged`
protocol concatenates the two files and splits them by stratified sampling,
which removes the distribution shift and reaches about 98.5% test accuracy.
Reports above 90% on NSL-KDD almost always use some form of the second protocol;
it is included here so the difference is visible rather than hidden, but the
distribution shift in `official` is the more meaningful measure of an intrusion
detector.

## Design notes

The GCN baseline runs on a kNN graph rather than on a clique expansion of the
hypergraph. NSL-KDD's categorical hyperedges are very large (the neptune flood
alone spans roughly forty thousand records), and expanding one into pairwise
edges yields a dense block on the order of the number of nodes squared. The HGNN
consumes such an edge directly through the sparse incidence matrix; the GCN
cannot, which is why it is given the standard bounded-degree graph instead. The
contrast is part of what the comparison is meant to show.

Training is full-batch and transductive within each split: the whole graph fits
in memory, and the model trained on the training hypergraph is applied to a test
hypergraph built by the same rules. Because the strategies define edges by
feature rules rather than by identity, those rules transfer to unseen records
without modification.

## Limitations

Results are reported on a single dataset. The `official`-split numbers are bound
by the R2L and U2R distribution shift and should be read per class rather than in
aggregate. The transductive setup rebuilds the hypergraph for each split; a
streaming deployment would need an incremental construction, which none of the
strategies here provide.
