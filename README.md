# HoSAFC

Code and processed datasets for **HoSAFC: Adaptive Structure-Attribute Fusion with Cut-Guided Learning for Attributed Bipartite Graph Clustering**.

Xiaoya Kuang, Longlong Lin, Ruikun Luo, Ya Li, and Tao Jia · **AAAI 2027, accepted**.
[Publication record](https://longlonglin.github.io/publications/#2027) · [SWU Graph Lab](https://swu-graph-lab.github.io/)

![Framework of HoSAFC](framework.png)

## Setup

Use Python 3.10. The supplied reference setup uses Linux and an NVIDIA RTX A4000
GPU with 16 GB memory.

```bash
git clone https://github.com/swu-graph-lab/HoSAFC.git
cd HoSAFC
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS, or
`.venv\Scripts\Activate.ps1` in Windows PowerShell, then install:

```bash
python -m pip install -r requirements.txt
```

For GPU runs, use a CUDA-enabled PyTorch build compatible with your system.
Use `--device cpu` for CPU training.

## Run

Run one seed on Cora:

```bash
python run.py --dataset Cora --seeds 0 --device cuda
```

Run five seeds on Cora:

```bash
python run.py --dataset Cora --seeds 0 1 2 3 4 --device cuda
```

Run all five datasets with the default seeds 0, 1, 2, 3, and 4:

```bash
python run.py --dataset all --device cuda
```

All commands run from the repository root. The `data/` directory includes
Cora, CiteSeer, MovieLens, Flickr, and BlogCatalog. Required relation profiles
are built automatically on the first run and reused thereafter.

The relation builder selects its own backend automatically. To explicitly
prepare all relation profiles on the CPU before training:

```bash
python prepare_relations.py --dataset all --backend cpu
```

Outputs are saved under `results/<Dataset>/seed<seed>/`. Completed runs are
skipped when the command is repeated. Use `--results-root` for a separate
experiment directory. For an incomplete run, `--retry-incomplete` archives its
existing output before restarting.

## Results and evaluation

Summarize completed runs:

```bash
python summarize.py --out metrics_summary.csv
```

The CSV records the completed seed IDs, their count, and the mean and population
standard deviation of ACC, NMI, ARI, and macro F1. Missing runs are not filled in;
check that `seeds_completed` is 5 before treating a row as a five-seed result.

The supplied evaluation applies K-means to the learned embeddings and selects
the evaluated epoch with the highest ground-truth ACC. The summary uses all
four metrics from that same epoch (`best_km_acc` in `summary.json`). The number
of clusters is inferred from the labels. This selection protocol is distinct
from using a fixed final epoch or label-free early stopping.

Each run saves `selected_labels.npy`, `selected_embedding.npy`, `summary.json`,
and `train.log`. Dataset-specific model and relation settings are in
`src/settings.py`.

## Checks

Check the presence of the five datasets and their statistics:

```bash
python run.py --dataset all --check
```

Run the included functional tests on a small synthetic graph:

```bash
python -m unittest discover -s tests -v
```

## Files

| File or directory | Purpose |
| --- | --- |
| `run.py` | Dataset and seed runner |
| `train.py` | Training and evaluation |
| `src/` | Model, metrics, relation operations, and settings |
| `prepare_relations.py`, `build_relations.py` | Relation profile construction |
| `summarize.py` | Aggregate completed runs |
| `verify_inputs.py` | Detailed input validation |
| `data/` | Five processed datasets |
| `tests/` | Functional checks |
