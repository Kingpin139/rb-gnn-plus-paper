# Reproducing the paper's experiments

These are the scripts that produced the results in "When Do Temporal Graph Layers Help Financial Fraud Detection? A Leak-Free Empirical Study with RB-GNN+ and Causal LightGBM". They are research scripts copied from the development runs, with every absolute `/workspace/...` path replaced by a configurable location (see `paths.py`).

No datasets, cached features, predictions or trained models are included. Download each dataset from its official source (see the **Data** section of the top-level README) and accept its terms.

## Folders

| Folder | Contents |
|---|---|
| `scorecard/` | Bank-terms scorecard for the earlier K=20 + guard system on all five datasets |
| `longrange/` | Sequential long-range residual stage (T-GRAB A/B/C) on S-FFSD and IEEE-CIS, plus the feature builders |
| `full_arch/` | Full four-layer architecture on Elliptic++, IBM AML and PaySim, plus the C feature engine `lr_acct_features.c` |
| `latency/` | Single-transaction speed and throughput tests (S-FFSD and IEEE-CIS) |
| `baselines/` | Standard graph-fraud baselines (CARE-GNN, PC-GNN, GTAN, TGN) on S-FFSD, IEEE-CIS and Elliptic++ |
| `prep/` | Builds the IBM AML and PaySim feature caches and the IEEE-CIS causal feature cache from the raw CSVs |
| `lib/` | Helper modules the scripts import (IEEE-CIS residual library, K=20 IEEE-CIS runner, S-FFSD ablation and gated-residual runners, evaluation utilities, C money-flow engine) |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `RBGNN_DATA_DIR` | `<repo>/data` | Raw datasets. Expected sub-folders: `ieee-fraud-detection/`, `sffsd/`, `elliptic-pp/`, `ibm-aml/`, `paysim/` |
| `RBGNN_OUTPUT_DIR` | `<repo>/outputs` | Caches and intermediate results shared between stages |

Each experiment folder also stores its own result files (JSON, logs, prediction caches). These are git-ignored.

```bash
pip install -e ".[dev,serving,lightgbm]"
export PYTHONPATH=src
export RBGNN_DATA_DIR=/path/to/datasets

# compile the C feature engines once
gcc -O2 -shared -fPIC -o scripts/reproduce/full_arch/liblracct.so scripts/reproduce/full_arch/lr_acct_features.c -lm
gcc -O2 -shared -fPIC -o scripts/reproduce/lib/rg73/libgfp.so scripts/reproduce/lib/rg73/gfp_engine.c -lm
```

## Known limitations

- The scripts were written to run in order on one machine, and later stages read cached files written by earlier stages. Run the stages in this order: `prep/`, then `scorecard/`, `longrange/`, `full_arch/`, then `latency/` and `baselines/`.
- The IEEE-CIS cache (`outputs/ieee_cache/`, including `split_arrays.npz`, `x_base_no_v.npy`, `group_b.npy`, `group_c_30d.npy` and `ieee_entities.npz`) and the Elliptic++ cache are produced by earlier development scripts that are not all included here. `prep/run_ieee_features.py` builds the IEEE-CIS group features, but the full IEEE-CIS cache build is not yet packaged.
- Some reference prediction files from earlier runs (for example the earlier S-FFSD K=20 sweep predictions) are read only for comparison checks.
- `latency/gen_ieee_lr_stream.py` regenerates `latency/ieee_lr_stream.py`; the checked-in copy is the verified version used for the speed test.
- The baseline models are re-implementations in `baselines/models.py`; no third-party baseline code is included.
