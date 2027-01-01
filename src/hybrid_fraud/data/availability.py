"""Strict history joins for synchronous or late observations in IEEE-CIS time units.

Each query uses the event's own current attributes. That event enters other rows'
history only after its observation time. A label becomes eligible after both
observation and confirmation. Unknown timestamps are represented by +infinity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .ieee_cis import AMOUNT_COL, ID_COL, LABEL_COL, TIME_COL, _key_series, entity_keys


def _clock(times, clock):
    if clock is None:
        return times.copy()
    a = np.asarray(clock, dtype=float)
    if a.shape != times.shape or np.any(a < times):
        raise ValueError("Each availability time must be aligned and >= event time")
    return np.where(np.isnan(a), np.inf, a)


def _strict_join(code, query, clock, ids, value, events=None):
    """A grouped prefix query at the first index with release >= query, excluding ties."""
    valid = np.flatnonzero((code >= 0) & np.isfinite(clock))
    p = valid[np.lexsort((ids[valid], clock[valid], code[valid]))]
    if not len(p):
        return np.zeros(len(query)), np.zeros(len(query)), np.full(len(query), np.nan)
    g = code[p]
    # Two-field search avoids lossy concatenation of entity ids and timestamps.
    index = np.rec.fromarrays([g, clock[p]], names="entity,clock")
    target = np.rec.fromarrays([code, query], names="entity,clock")
    j = index.searchsorted(target, side="left") - 1
    seen = (j >= 0) & (g[j] == code)
    sizes = (
        np.arange(len(g))
        - np.maximum.accumulate(np.where(np.r_[True, g[1:] != g[:-1]], np.arange(len(g)), 0))
        + 1
    )
    grouped = pd.Series(value[p]).groupby(g, sort=False)
    totals = grouped.cumsum().to_numpy()
    recency = np.full(len(code), np.nan)
    if events is not None:
        latest = pd.Series(events[p]).groupby(g, sort=False).cummax().to_numpy()
        recency[seen] = query[seen] - latest[j[seen]]
    return np.where(seen, sizes[j], 0), np.where(seen, totals[j], 0.0), recency


def available_features(
    df,
    *,
    observed_at=None,
    label_available_at=None,
    label_mask=None,
    smoothing=20.0,
    card_key="card1_addr1_d1",
    entities=None,
):
    """Return float32 features and names in the same order as entity_aggregate_features.

    No release clock means no labels. Filtered or pending outcomes never enter either
    denominator. All clocks are per row, in seconds on the same timeline.
    """
    from .graph_features import DEFAULT_ENTITIES, FEATURES_PER_ENTITY

    if not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("smoothing must be finite and nonnegative")
    t = df[TIME_COL].to_numpy(dtype=float)
    amt = df[AMOUNT_COL].to_numpy(dtype=float)
    if not len(t) or not np.isfinite(t).all() or not np.isfinite(amt).all() or np.any(amt < 0):
        raise ValueError("Expected finite times and nonnegative finite amounts")
    ids = df[ID_COL].to_numpy() if ID_COL in df else np.arange(len(t))
    if pd.isna(ids).any() or not pd.Index(ids).is_unique:
        raise ValueError("Duplicate or missing TransactionID")
    observed = _clock(t, observed_at)
    release = (
        np.full(len(t), np.inf)
        if label_available_at is None
        else np.maximum(observed, _clock(t, label_available_at))
    )
    if label_mask is not None:
        mask = np.asarray(label_mask, bool)
        if mask.shape != t.shape:
            raise ValueError("Mismatched label eligibility")
        release[~mask] = np.inf
    resolved = np.isfinite(release)
    y = np.zeros(len(t))
    if resolved.any():
        y[resolved] = df.loc[resolved, LABEL_COL].to_numpy(dtype=float)
        if not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("Released outcomes must be binary")
    eligible = np.flatnonzero(resolved)
    order = eligible[np.argsort(release[eligible], kind="stable")]
    n = np.searchsorted(release[order], t, side="left")
    prior = np.divide(
        np.r_[0.0, np.cumsum(y[order])][n], n, out=np.full(len(t), np.nan), where=n > 0
    )
    keys = entity_keys(df, card_key)
    keys["card1"] = _key_series(df, ["card1"])
    blocks, names = [], []
    for prefix, rel in DEFAULT_ENTITIES if entities is None else entities:
        code = pd.factorize(keys[rel])[0]
        cnt, total, age = _strict_join(code, t, observed, ids, amt, events=t)
        count, positive, _ = _strict_join(code, t, release, ids, y)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            mean = total / cnt
            ratio = np.where(mean > 0, amt / mean, np.nan)
            rate = (positive + smoothing * prior) / (count + smoothing)
            block = np.column_stack([cnt, mean, ratio, age, rate, count]).astype(np.float32)
        block[code < 0] = np.nan
        block[~np.isfinite(block)] = np.nan
        names.extend(f"{prefix}__{col}" for col in FEATURES_PER_ENTITY)
        blocks.append(block)
    return np.concatenate(blocks, axis=1), names


def prior_index(keys, t, observed, ids):
    """Last *arriving* eligible neighbour. Break simultaneous arrivals by stable ID."""
    code = pd.factorize(keys)[0]
    valid = np.flatnonzero((code >= 0) & np.isfinite(observed))
    if not len(valid):
        return np.full(len(t), -1, dtype=np.int64)
    ix = valid[np.lexsort((ids[valid], observed[valid], code[valid]))]
    idx = np.rec.fromarrays([code[ix], observed[ix]], names="group,ts")
    query = np.rec.fromarrays([code, t], names="group,ts")
    pos = idx.searchsorted(query, side="left") - 1
    prev = ix[pos]
    ok = (pos >= 0) & (code[prev] == code)
    if np.any(t[prev[ok]] >= t[ok]):
        raise ValueError("Nonhistorical edge")
    return np.where(ok, prev, -1)
