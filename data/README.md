# Data

This project uses the **NSL-KDD** intrusion-detection dataset.

Place these two files here (they are gitignored):

- `KDDTrain+.txt`
- `KDDTest+.txt`

Source: <https://www.unb.ca/cic/datasets/nsl.html> (Canadian Institute for
Cybersecurity). The files are headerless CSV; column names are defined in
[`src/data.py`](../src/data.py) (`COLUMNS`).

**Important properties that shape the whole project:**

- The test set (`KDDTest+`) is drawn from a *different distribution* than train
  and contains attack types never seen in training. This is by design, to test
  generalization to novel attacks — and it caps achievable accuracy on the
  official split.
- Raw `attack` labels are fine-grained names (23 in train, 38 in test). We fold
  them into 5 canonical categories — Normal, DoS, Probe, R2L, U2R — via a
  **shared** encoder so a label means the same thing across splits.
