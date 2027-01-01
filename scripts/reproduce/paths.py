"""Configurable locations for the paper reproduction scripts.

Every absolute ``/workspace/...`` path used by the original experiment scripts was
replaced by one of the directories below. Each can be overridden with an
environment variable:

* ``RBGNN_DATA_DIR``   raw datasets, one sub-folder per dataset (default ``<repo>/data``)
* ``RBGNN_OUTPUT_DIR`` caches, predictions and result files (default ``<repo>/outputs``)

The repository root and this ``scripts/reproduce`` folder are found from this file,
so the scripts work from any checkout location.
"""
from __future__ import annotations

import os
from pathlib import Path

REPRODUCE_DIR = Path(__file__).resolve().parent
REPO_ROOT = REPRODUCE_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"

DATA_DIR = Path(os.environ.get("RBGNN_DATA_DIR", REPO_ROOT / "data")).resolve()
OUTPUT_DIR = Path(os.environ.get("RBGNN_OUTPUT_DIR", REPO_ROOT / "outputs")).resolve()

LIB_DIR = REPRODUCE_DIR / "lib"
IEEE_K20_DIR = LIB_DIR / "ieee_k20"
SFFSD_LIB_DIR = LIB_DIR / "sffsd"
RG73_DIR = LIB_DIR / "rg73"
PREP_DIR = REPRODUCE_DIR / "prep"

SCORECARD_DIR = REPRODUCE_DIR / "scorecard"
LONGRANGE_DIR = REPRODUCE_DIR / "longrange"
FULL_ARCH_DIR = REPRODUCE_DIR / "full_arch"
LATENCY_DIR = REPRODUCE_DIR / "latency"
BASELINES_DIR = REPRODUCE_DIR / "baselines"

# Result / cache folders written by earlier experiment stages (never committed).
# The experiment folders double as output folders: the scripts both import helper
# modules from them and write their results there. Generated files are git-ignored.
SCORECARD_OUT = SCORECARD_DIR
LONGRANGE_OUT = LONGRANGE_DIR
FULL_ARCH_OUT = FULL_ARCH_DIR
LATENCY_OUT = LATENCY_DIR
BASELINES_OUT = BASELINES_DIR
IEEE_CACHE = OUTPUT_DIR / "ieee_cache"
IMPROVEMENT_RESULTS = OUTPUT_DIR / "improvement_results"
IEEE_K20_RESULTS = OUTPUT_DIR / "ieee_k20_results"
TGRAB_RESULTS = OUTPUT_DIR / "tgrab_results"
CALM_GUARD_OUT = OUTPUT_DIR / "calm_guard"
SHORT_LONG_OUT = OUTPUT_DIR / "short_long"

IEEE_DATA = DATA_DIR / "ieee-fraud-detection"
SFFSD_DATA = DATA_DIR / "sffsd"
ELLIPTIC_DATA = DATA_DIR / "elliptic-pp"
IBM_AML_DATA = DATA_DIR / "ibm-aml"
PAYSIM_DATA = DATA_DIR / "paysim"

for _d in (OUTPUT_DIR,):
    _d.mkdir(parents=True, exist_ok=True)
