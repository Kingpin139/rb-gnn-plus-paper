"""Generate streaming IEEE-CIS long-range feature class from the batch extractor (v2)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import re
from pathlib import Path

SRC = Path(str(paths.LATENCY_DIR) + "/ieee_longrange_features.py").read_text()
lines = SRC.splitlines()
fn_start = next(k for k, l in enumerate(lines) if l.startswith("def compute_ieee_longrange_features"))
fn_end = next(k for k in range(fn_start + 1, len(lines)) if lines[k].startswith("def "))

def find(sub, start):
    for k in range(start, fn_end):
        if lines[k].strip() == sub or lines[k].strip().startswith(sub):
            return k
    raise ValueError(sub)

i_state0 = find("X = np.zeros((n, len(names))", fn_start)
i_loop = find("i = 0", i_state0)
i_read = find("# 1. Read features strictly from past state", i_loop)
i_for_read = find("for idx in range(i, j):", i_read)
i_upd = find("# 2. Update state strictly AFTER reading features", i_for_read)
i_for_upd = find("for idx in range(i, j):", i_upd)
i_ret = find("return X, names, groups", i_for_upd)
print("idx", i_state0, i_loop, i_read, i_for_read, i_upd, i_for_upd, i_ret)

state_lines = lines[i_state0:i_loop]
prologue = lines[i_loop + 1:i_read]
read_body = lines[i_for_read + 1:i_upd]
upd_body = lines[i_for_upd + 1:i_ret]

state_names = set()
for ln in state_lines:
    m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_, ]*?)\s*(:[^=]+)?=", ln)
    if m:
        for nm in m.group(1).split(","):
            state_names.add(nm.strip())
state_names |= {"prior", "tot_pos", "tot_lbl", "pending", "k_sm", "two_pi", "inv_day", "inv_week", "inv_month", "n_a", "n_b"}
state_names.discard("X")
pro_names = set()
for ln in prologue:
    m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_, ]*?)\s*=", ln)
    if m:
        for nm in m.group(1).split(","):
            pro_names.add(nm.strip())
pro_names -= {"i", "j", "t_cur"}
shared = state_names | pro_names | {"uid_id", "c1_id", "dev_id", "em_id", "ad_id", "amt", "y", "times", "label_delay",
                                    "_add_bounded", "_fr"}
shared -= {"_", "pu", "pc", "pd_", "pe", "pa", "py"}

def conv(block, src_indent, dst_indent):
    out = []
    for ln in block:
        if not ln.strip():
            out.append("")
            continue
        s = ln[src_indent:]
        s = re.sub(r"(?<![\w.])[A-Za-z_][A-Za-z0-9_]*", lambda m: "self." + m.group(0) if m.group(0) in shared else m.group(0), s)
        s = s.replace("X[idx,", "X[0,")
        out.append(" " * dst_indent + s)
    return out

init = conv(state_lines, 4, 8)
init = [l for l in init if not l.strip().startswith("self.X = np.zeros")]
# drop nested helper defs in init
clean = []
skip = False
for l in init:
    if l.strip().startswith("def _add_bounded") or l.strip().startswith("def _fr"):
        skip = True
        continue
    if skip:
        if l.strip() == "" or l.startswith(" " * 9):
            continue
        skip = False
    clean.append(l)
init = clean

pro = conv(prologue, 8, 8)
pro2 = []
skipw = False
for p in pro:
    st = p.strip()
    if st.startswith("j = i + 1") or st.startswith("while j < n and"):
        skipw = st.startswith("while")
        continue
    if skipw and st == "j += 1":
        skipw = False
        continue
    pro2.append(p.replace("self.times[i]", "self.times[idx]"))
pro = pro2
rd = conv(read_body, 12, 8)
up = conv(upd_body, 12, 8)
up = [u for u in up if u.strip() != "i = j"]

header = '''"""Streaming IEEE-CIS long-range (T-GRAB A/B/C) features, auto-generated from
rg82-longrange/ieee_longrange_features.py. Verified identical in verify_ieee_stream.py.

Tie handling: rows sharing a timestamp do not see each other. Call begin(idx) for the first row of a
timestamp group, featurize() each row of the group, then update() each row of the group."""
import math
from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple
import numpy as np
from ieee_longrange_features import encode_entity, DAY, DELAY_30D


class IEEELongRangeStream:
    def __init__(self, times, amt, y, entities, label_delay=DELAY_30D):
        self.times = np.asarray(times, dtype=np.float64)
        self.amt = amt
        self.y = y
        self.label_delay = label_delay
        uid_id, n_uid = encode_entity(entities["uid"])
        c1_id, n_c1 = encode_entity(entities["card1"])
        dev_id, n_dev = encode_entity(entities["device"])
        em_id, n_em = encode_entity(entities["p_email"])
        ad_id, n_ad = encode_entity(entities["address"])
        self.uid_id, self.c1_id, self.dev_id, self.em_id, self.ad_id = uid_id, c1_id, dev_id, em_id, ad_id
        self.n_feat = 44
'''
methods = '''
    @staticmethod
    def _add_bounded(lst, val, cap=16):
        if val in lst:
            return False
        if len(lst) >= cap:
            lst.pop(0)
        lst.append(val)
        return True

    def _fr(self, pos, lbl, pr):
        return (pos + self.k_sm * pr) / (lbl + self.k_sm)
'''
text = (header + "\n".join(init) + "\n" + methods
        + "\n    def begin(self, idx):\n" + "\n".join(pro) + "\n"
        + "\n    def featurize(self, idx, X):\n        t_cur = self.times[idx]\n" + "\n".join(rd) + "\n        return X\n"
        + "\n    def update(self, idx):\n        t_cur = self.times[idx]\n" + "\n".join(up) + "\n")
Path(str(paths.LATENCY_DIR) + "/ieee_lr_stream.py").write_text(text)
print("written", len(text.splitlines()))
