# RB-GNN+ / Hybrid Fraud Intelligence

**Code for the paper "When Do Temporal Graph Layers Help Financial Fraud Detection? A Leak-Free Empirical Study with RB-GNN+ and Causal LightGBM"**
by Tanvir Mahtab ([ORCID 0009-0000-7343-7527](https://orcid.org/0009-0000-7343-7527)).

[![CI](https://github.com/Kingpin139/rb-gnn-plus-paper/actions/workflows/ci.yml/badge.svg)](https://github.com/Kingpin139/rb-gnn-plus-paper/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.35536399-blue)](https://doi.org/10.6084/m9.figshare.35536399)

> This is the code repository cited by the paper. It starts from a fresh history and contains the model and pipeline code, the leak-free evaluation tests, and the scripts used for the paper's experiments. The full development history, with every code commit and its original date from 27 November 2026 onward, is kept in [Kingpin139/hybrid-fraud-intelligence](https://github.com/Kingpin139/hybrid-fraud-intelligence). The paper is published on Figshare: [10.6084/m9.figshare.35536399](https://doi.org/10.6084/m9.figshare.35536399).

## Paper

- Current paper (19 pages, the revised 2 January 2027 version, same as Figshare version 2): [`paper/RB-GNN-plus_Paper.pdf`](paper/RB-GNN-plus_Paper.pdf), with its LaTeX source in [`paper/source/`](paper/source/).
- Earlier version of the paper (16 pages, the version first published on Figshare): [`earlier_versions/RB-GNN-plus_Paper_earlier_version_v1.pdf`](earlier_versions/RB-GNN-plus_Paper_earlier_version_v1.pdf), kept for the record.

## What this is

Real-time fraud and anti-money-laundering (AML) systems have to do two things at once: use the long history of established accounts, and catch fraud that arrives in waves, in new accounts, or through chains of mule accounts, without flooding investigators with false alarms during quiet periods.

RB-GNN+ / Hybrid Fraud Intelligence is a four-layer system built so that no step can see the future ("leak-free"):

| Layer | What it does | Code |
|---|---|---|
| 1. Causal features | Point-in-time tabular and money-flow features, computed only from transactions strictly before the current one, with realistic label delays | `src/hybrid_fraud/data/` |
| 2. Engines | A causal LightGBM model plus a K=20 recency-biased temporal GRU graph network (`TemporalGRUGNN`) that reacts to fraud waves | `src/hybrid_fraud/models/calm_guard.py` |
| 3. Long-range stage | A residual stage that looks for longer-range patterns: repeating rhythms (A), delayed cause and effect (B), and 2-3 hop graph links (C). A weight `alpha`, tuned on validation data only, lets it switch itself off when it does not help | `src/hybrid_fraud/data/long_range_features.py`, `src/hybrid_fraud/models/long_range.py` |
| 4. Calm-period guard | A label-free guard that stays on LightGBM during quiet traffic and shifts weight to the wave engine only when recent high-risk flags rise | `src/hybrid_fraud/models/calm_guard.py` |

The long-range stage is inspired by the T-GRAB benchmark of Shenyang (Andy) Huang et al. (KDD 2026, [arXiv:2507.10183](https://arxiv.org/abs/2507.10183)).

Every dataset passed two leak checks with an exact maximum change of 0.0: a future-perturbation and label-delay perturbation test (Leak Gate 1f), and a causality audit of the guard (Leak Gate 2).

## Results

Mean over seeds. "Frauds caught" counts frauds among the top 5% highest-scored transactions (the alert budget). False alarms (FA) are counted per 1,000 normal transactions.

| Dataset (seeds) | Model | Frauds caught (top 5%) | All FA / 1k | Calm-period FA / 1k | PR-AUC | Stage-3 weight alpha |
|---|---|---:|---:|---:|---:|---:|
| S-FFSD (10) | LightGBM (10-seed) | 152.9 | 22.31 | 0.00 | 0.6992 | - |
| | K=20 + guard (matched 10-seed base) | 252.0 | 32.08 | 0.06 | 0.8246 | - |
| | **Full RB-GNN+** | **256.4** | **24.65** | **0.06** | **0.8332** | 1.36 |
| IBM AML, HI-Small (3) | LightGBM + money-flow features | 1,454.0 | 68.49 | 50.01 | 0.7544 | - |
| | K=20 + guard | 1,454.0 | 71.79 | 53.23 | 0.7560 | - |
| | **Full RB-GNN+** | **1,457.0** | **71.16** | **62.96** | **0.7718** | 1.15 |
| IEEE-CIS (3) | LightGBM | 1,952.0 | 35.85 | 34.81 | 0.6109 | - |
| | K=20 + guard | 1,953.7 | 35.64 | 34.57 | 0.6108 | - |
| | **Full RB-GNN+** | **1,953.7** | **35.64** | **34.57** | **0.6108** | 0.00 |
| Elliptic++ (5) | LightGBM | 737.0 | 0.00 | 0.00 | 0.7851 | - |
| | K=20 + guard | 737.0 | 0.00 | 0.00 | 0.7851 | - |
| | **Full RB-GNN+** | **736.6** | **0.00** | **0.00** | **0.7849** | 0.17 |
| PaySim (3), sanity check | LightGBM | 4,010.0 | 43.10 | 48.83 | 1.0000 | - |
| | **Full RB-GNN+** | **4,010.0** | **43.10** | **48.83** | **1.0000** | 0.00 |

**In short:** the full system helps where fraud comes in waves (S-FFSD) or moves through multi-hop chains (IBM AML). On IEEE-CIS, Elliptic++ and PaySim, the long-range stage switches itself off on validation (alpha = 0 on 3/3, 4/5 and 3/3 seeds), keeping PR-AUC neutral.

**Honest caveats**

- On S-FFSD, compared with K=20 + guard on the same 10-seed LightGBM base, the full system reduces overall false alarms by 23% (24.65 vs. 32.08 per 1,000; 9 wins / 1 tie). It has higher PR-AUC on 8/10 seeds. The gain in top-5% frauds caught is small (256.4 vs. 252.0; 4 wins / 3 ties / 3 losses), and calm-period false alarms are tied at 0.06 per 1,000.
- On S-FFSD, the 10-seed LightGBM raises slightly fewer overall false alarms than the full system (22.31 vs. 24.65 per 1,000), but catches fewer top-5% frauds (152.9 vs. 256.4) and has lower PR-AUC (0.6992 vs. 0.8332).
- On IBM AML, calm-period false alarms are 62.96 per 1,000 normal transactions, compared with 53.23 for K=20 + guard and 50.01 for LightGBM (still below the older unguarded K=5 model, 65.53).
- On Elliptic++ the older unguarded K=5 model catches slightly more illicit transactions (745.4 vs 736.6).
- On Elliptic++, the alert threshold chosen on validation data is above the score of every normal test transaction, which is why the reported false-alarm rate at that threshold is exactly zero.
- PaySim is a synthetic dataset that is trivially easy here (every model catches all frauds). It is kept only as a sanity check.

### Earlier results

The earlier results published on 2 January 2027 used a cached single-seed LightGBM on S-FFSD, both on its own and as the base for K=20 + guard. They are kept here for the record.

| Dataset (seeds) | Model | Frauds caught (top 5%) | All FA / 1k | Calm-period FA / 1k | PR-AUC | Stage-3 weight alpha |
|---|---|---:|---:|---:|---:|---:|
| S-FFSD (10) | LightGBM (cached single-seed) | 154.0 | 36.92 | 0.61 | 0.6654 | - |
| | K=20 + guard (cached single-seed base) | 253.0 | 38.17 | 0.30 | 0.8159 | - |

Against this earlier cached-base K=20 + guard, the full system reduced overall false alarms by 35% (24.65 vs. 38.17 per 1,000) and had higher PR-AUC on 10/10 seeds. In top-5% frauds caught it had 3 wins / 3 ties / 4 losses, a small difference that was not statistically significant.

## Installation

```bash
git clone https://github.com/Kingpin139/rb-gnn-plus-paper.git
cd rb-gnn-plus-paper
python -m venv .venv && source .venv/bin/activate
pip install "torch>=2.1.0,<2.15" --index-url https://download.pytorch.org/whl/cpu   # CPU build
pip install -e ".[dev,serving,lightgbm]"
```

## Data

No datasets are included in this repository, and none may be redistributed with it. Download each one from its source and accept its terms:

| Dataset | Where to get it | Terms |
|---|---|---|
| IEEE-CIS Fraud Detection | Kaggle competition [`ieee-fraud-detection`](https://www.kaggle.com/c/ieee-fraud-detection) (`train_transaction.csv`, `train_identity.csv`) | Competition rules: non-commercial use, and the data must not be redistributed. Accept the rules on Kaggle first. |
| S-FFSD | [AI4Risk/antifraud](https://github.com/AI4Risk/antifraud) (`data/S-FFSD.zip`) | Repository code is GPL-3.0; no separate data licence is stated. |
| IBM AML (HI-Small) | Kaggle [`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) (`HI-Small_Trans.csv`) | CDLA-Sharing-1.0 |
| Elliptic++ | [git-disl/EllipticPlusPlus](https://github.com/git-disl/EllipticPlusPlus) | No licence file in the repository; check with the authors before redistributing. |
| PaySim | Kaggle [`ealaxi/paysim1`](https://www.kaggle.com/datasets/ealaxi/paysim1) | CC BY-SA 4.0 |
| Feedzai BAF | Kaggle [`sgpjesus/bank-account-fraud-dataset-neurips-2022`](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) | CC BY-NC-SA 4.0 (non-commercial, share-alike) |

```bash
pip install kaggle
kaggle competitions download -c ieee-fraud-detection -p data/ieee-fraud-detection
kaggle datasets download -d ealaxi/paysim1 -p data/paysim --unzip
kaggle datasets download -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml -p data/ibm-aml --unzip
```

## How to reproduce

```bash
pytest                                   # 150 tests, no real data needed (synthetic / fake data)
python examples/inference_demo.py        # scoring demo
python examples/rbgnn_plus_demo.py       # RBGNN+ on synthetic data
python examples/train_ieee_cis.py --help # IEEE-CIS training script
```

The model layers used in the paper are in `src/hybrid_fraud/`:
`data/long_range_features.py`, `models/long_range.py`, `models/calm_guard.py`, and the dataset loaders in `data/`.

The scripts that produced the original five-dataset results (including the earlier S-FFSD results above), the speed test and the standard-model comparisons are in [`scripts/reproduce/`](scripts/reproduce/). See [`scripts/reproduce/README.md`](scripts/reproduce/README.md) for how to set the data and output folders and what each script needs.

Trained weights are not included.

## Repository layout

```
src/hybrid_fraud/   model, feature, data-loading, serving and API code
tests/              test suite
examples/           runnable demos and training scripts
scripts/            model save/load utilities and `scripts/reproduce/` (paper experiment scripts)
config/             configuration (config.yaml)
docs/               architecture notes and the earlier project README (docs/README_project_reference.md)
```

## Citation

```bibtex
@misc{mahtab2027rbgnnplus,
  title  = {When Do Temporal Graph Layers Help Financial Fraud Detection? A Leak-Free Empirical Study with RB-GNN+ and Causal LightGBM},
  author = {Mahtab, Tanvir},
  year   = {2027},
  doi    = {10.6084/m9.figshare.35536399},
  url    = {https://figshare.com/articles/preprint/When_Do_Temporal_Graph_Layers_Help_Financial_Fraud_Detection_A_Leak-Free_Empirical_Study_with_RB-GNN_and_Causal_LightGBM/35536399}
}
```

See also [CITATION.cff](CITATION.cff).

## License

Code is released under the [MIT License](LICENSE). The datasets are not covered by this licence and remain under their own terms.
