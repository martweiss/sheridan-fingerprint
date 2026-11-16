"""Dataset-level analysis helpers for the Sheridan descriptors.

Take a list of SMILES, featurise it into one wide count frame, and summarise the
feature space — width, growth, and density (sparsity, sharing, most-common
features). Everything composes: ``featurize`` returns a polars frame that the
other functions consume, so you can reuse it across datasets.

    from sheridan_fingerprint.analysis import featurize, density_report
    feats = featurize(smiles_list, workers=16)
    report = density_report(feats)         # dict of polars frames
    report["summary"]

``featurize`` and ``analyze`` parallelise with a ``spawn`` pool, so they are
robust to whatever the parent process already imported/used (notably polars,
whose thread pool would deadlock a ``fork``ed child). ``spawn`` requires the
entry point to be import-safe: call these from a script guarded by
``if __name__ == "__main__":`` or a subprocess — NOT from an unguarded
REPL/heredoc, where ``spawn`` cannot re-import ``__main__`` and will raise.
"""
from __future__ import annotations

import os
from collections import Counter
from contextlib import contextmanager
from multiprocessing import get_context

import numpy as np
import polars as pl

from .descriptors import SheridanDescriptors

FAMILIES = ("AP", "BP", "HP", "CP", "TT", "BT", "HT", "CT")

_THREAD_VARS = ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS")


@contextmanager
def _single_threaded_workers():
    """One thread per worker — otherwise N workers each spin up a per-core
    thread pool and oversubscribe the machine. Spawned workers inherit
    ``os.environ`` when they start, so the variables are set only while the pool
    is alive and then removed: the calling process (and whatever else it
    imports) keeps its own threading. Values the user already set are kept."""
    added = [v for v in _THREAD_VARS if v not in os.environ]
    os.environ.update(dict.fromkeys(added, "1"))
    try:
        yield
    finally:
        for v in added:
            os.environ.pop(v, None)


# --- featurisation --------------------------------------------------------
def _featurize_chunk(args):
    smiles_chunk, descriptors = args
    fe = (SheridanDescriptors(descriptors=descriptors) if descriptors
          else SheridanDescriptors())
    return fe.transform(smiles_chunk)


def featurize(smiles, descriptors=None, workers=16, chunk=200) -> pl.DataFrame:
    """Featurise a list of SMILES into one wide Int32 count frame.

    Returns a polars frame with a ``SMILES`` column plus one column per feature
    key; row order matches the input. Featurisation is fanned out over
    ``workers`` processes (``spawn``); pass ``workers=1`` to run in-process.
    Do not call with ``workers>1`` directly inside a Jupyter kernel — run it
    from a script/subprocess (see module docstring).

    Parameters
    ----------
    smiles : iterable of str
    descriptors : iterable of str, optional
        Subset of families to compute; defaults to all eight.
    workers : int
        Worker processes. Capped at the number of chunks.
    chunk : int
        Molecules per task.
    """
    smiles = list(smiles)
    if workers <= 1 or len(smiles) <= chunk:
        fe = (SheridanDescriptors(descriptors=descriptors) if descriptors
              else SheridanDescriptors())
        return fe.transform(smiles)

    tasks = [(smiles[i:i + chunk], descriptors)
             for i in range(0, len(smiles), chunk)]
    workers = min(workers, len(tasks))
    with _single_threaded_workers(), get_context("spawn").Pool(workers) as pool:
        frames = pool.map(_featurize_chunk, tasks)          # order preserved
    df = pl.concat(frames, how="diagonal")                  # union cols, fill null
    feat_cols = [c for c in df.columns if c != "SMILES"]
    df = df.with_columns(pl.col(feat_cols).fill_null(0).cast(pl.Int32))
    return df.select(["SMILES", *sorted(feat_cols)])


# --- shared matrix view ---------------------------------------------------
def to_matrix(feats: pl.DataFrame):
    """Return the (molecules x features) Int32 array and the feature names."""
    cols = [c for c in feats.columns if c != "SMILES"]
    return feats.select(cols).to_numpy(), cols


def _stats(feats):
    """Materialise the matrix once and derive the per-row / per-column vectors
    every density function needs."""
    X, cols = to_matrix(feats)
    nz = X != 0
    return {
        "X": X, "cols": cols, "nz": nz,
        "n_rows": X.shape[0], "n_cols": X.shape[1],
        "per_row": nz.sum(axis=1),                      # features per molecule
        "per_col": nz.sum(axis=0),                      # molecules per feature
        "total": X.sum(axis=0, dtype=np.int64),         # occurrences per feature
    }


# --- width & growth -------------------------------------------------------
def per_family_columns(feats: pl.DataFrame) -> pl.DataFrame:
    """Feature-column count per descriptor family."""
    cols = [c for c in feats.columns if c != "SMILES"]
    return (pl.DataFrame({"family": list(FAMILIES),
                          "feature_cols": [sum(c.startswith(f + "_") for c in cols)
                                           for f in FAMILIES]})
            .sort("feature_cols", descending=True))


def feature_growth(feats: pl.DataFrame, steps=None) -> pl.DataFrame:
    """Distinct feature columns as a function of molecule count.

    Uses row prefixes of the already-built frame (rows are in input order), so
    no re-featurisation happens.
    """
    X, _ = to_matrix(feats)
    nz = X != 0
    n = X.shape[0]
    if steps is None:
        steps = [s for s in (100, 300, 1000, 3000, 10_000, 30_000, 100_000)
                 if s < n] + [n]
    return pl.DataFrame([{"n_mols": int(k),
                          "feature_cols": int(nz[:k].any(axis=0).sum())}
                         for k in steps])


# --- density --------------------------------------------------------------
def most_common(feats: pl.DataFrame, by="molecules", k=15) -> pl.DataFrame:
    """Top ``k`` features by ``"molecules"`` (document frequency) or ``"count"``
    (total occurrences)."""
    s = _stats(feats)
    metric = s["per_col"] if by == "molecules" else s["total"]
    idx = np.argsort(-metric)[:k]
    return pl.DataFrame({
        "feature": [s["cols"][i] for i in idx],
        "molecules": [int(s["per_col"][i]) for i in idx],
        "pct_mols": [round(100 * s["per_col"][i] / s["n_rows"], 1) for i in idx],
        "total_count": [int(s["total"][i]) for i in idx],
    })


def per_family_density(feats: pl.DataFrame) -> pl.DataFrame:
    """Per-family density, average features per molecule, and singleton share."""
    s = _stats(feats)
    rows = []
    for f in FAMILIES:
        idx = [j for j, c in enumerate(s["cols"]) if c.startswith(f + "_")]
        if not idx:
            continue
        sub = s["nz"][:, idx]
        rows.append({"family": f, "features": len(idx),
                     "density_pct": round(100 * sub.mean(), 3),
                     "avg_per_mol": round(sub.sum(axis=1).mean(), 1),
                     "singleton_pct": round(100 * (s["per_col"][idx] == 1).mean(), 1)})
    return pl.DataFrame(rows).sort("density_pct", descending=True)


def density_summary(feats: pl.DataFrame) -> pl.DataFrame:
    """Headline sparsity / sharing metrics for the whole matrix."""
    s = _stats(feats)
    per_row, per_col = s["per_row"], s["per_col"]
    n_rows, n_cols = s["n_rows"], s["n_cols"]
    return pl.DataFrame({"metric": [
        "matrix density", "avg features / molecule", "median features / molecule",
        "features total", "singletons (in exactly 1 molecule)",
        "shared (in >= 2 molecules)", "common (in >= 1% of molecules)",
        "core (in >= 50% of molecules)",
    ], "value": [
        f"{100 * s['nz'].mean():.3f}%",
        f"{per_row.mean():.1f}",
        f"{int(np.median(per_row))}",
        f"{n_cols:,}",
        f"{int((per_col == 1).sum()):,}  ({100 * (per_col == 1).mean():.1f}%)",
        f"{int((per_col >= 2).sum()):,}  ({100 * (per_col >= 2).mean():.1f}%)",
        f"{int((per_col >= 0.01 * n_rows).sum()):,}",
        f"{int((per_col >= 0.50 * n_rows).sum()):,}",
    ]})


def density_report(feats: pl.DataFrame, top_k=15) -> dict:
    """All density tables in one call (materialises the matrix once):
    ``summary``, ``top_by_molecules``, ``top_by_count``, ``per_family``."""
    return {
        "summary": density_summary(feats),
        "top_by_molecules": most_common(feats, by="molecules", k=top_k),
        "top_by_count": most_common(feats, by="count", k=top_k),
        "per_family": per_family_density(feats),
    }


# --- streaming analysis (memory-bounded, any dataset size) ----------------
# For large libraries the dense matrix is infeasible (a 739k x ~100k Int32 frame
# is hundreds of GB). Instead we featurise in chunks and fold each chunk into
# compact per-feature accumulators, never holding the whole matrix. Peak memory
# is a handful of transient chunk frames plus the accumulators.
def _chunk_aggregate(args):
    """Featurise one chunk and reduce it to compact stats (runs in a worker):
    per-feature document frequency and total count within the chunk, plus the
    feature count of each molecule. Returns dicts/list, not the frame, so IPC
    stays small."""
    smiles_chunk, descriptors = args
    fe = (SheridanDescriptors(descriptors=descriptors) if descriptors
          else SheridanDescriptors())
    df = fe.transform(smiles_chunk)
    cols = [c for c in df.columns if c != "SMILES"]
    if not cols:
        return {}, {}, [0] * df.height
    X = df.select(cols).to_numpy()
    nz = X != 0
    doc = dict(zip(cols, nz.sum(axis=0).tolist()))
    tot = dict(zip(cols, X.sum(axis=0, dtype=np.int64).tolist()))
    return doc, tot, nz.sum(axis=1).tolist()


def _default_growth_steps(n):
    return [s for s in (100, 300, 1000, 3000, 10_000, 30_000, 100_000, 300_000)
            if s < n] + [n]


def analyze(smiles, descriptors=None, workers=16, chunk=2000,
            growth_steps=None, progress=False) -> dict:
    """Stream a SMILES list through featurisation and return a density report
    without ever materialising the full matrix.

    Featurises ``chunk``-molecule tasks across ``workers`` spawn processes
    (ordered), folding each chunk's per-feature document frequency / total
    count and per-molecule feature counts into running accumulators. Suitable
    for arbitrarily large datasets. Call from a script/subprocess, not directly
    inside a Jupyter kernel (see module docstring).

    With ``progress=True`` a one-line status is printed (and flushed) roughly
    every 5% of chunks — plain newline-terminated text, so it streams cleanly
    when this runs in a subprocess whose output a notebook is reading.

    Returns a dict with ``n_molecules``, ``n_features``, ``density_pct``,
    ``avg_per_mol``, the numpy vectors ``per_row`` / ``per_col`` (for plots),
    a ``vocab`` frame (feature, molecules, total_count), and the tables
    ``summary`` / ``per_family`` / ``top_by_molecules`` / ``top_by_count`` /
    ``growth``.
    """
    smiles = list(smiles)
    n = len(smiles)
    tasks = [(smiles[i:i + chunk], descriptors) for i in range(0, n, chunk)]
    n_tasks = len(tasks)
    workers = max(1, min(workers, n_tasks))
    log_every = max(1, n_tasks // 20)

    steps = sorted({s for s in (growth_steps or _default_growth_steps(n))
                    if 0 < s <= n} | {n})
    step_iter = iter(steps)
    next_step = next(step_iter, None)

    doc_freq: Counter = Counter()
    total: Counter = Counter()
    per_row: list = []
    seen: set = set()
    growth: list = []
    seen_ct = 0

    with _single_threaded_workers(), get_context("spawn").Pool(workers) as pool:
        for done, (doc, tot, rowk) in enumerate(
                pool.imap(_chunk_aggregate, tasks), start=1):
            for c, z in doc.items():
                doc_freq[c] += z
                seen.add(c)
            for c, sv in tot.items():
                total[c] += sv
            per_row.extend(rowk)
            seen_ct += len(rowk)
            while next_step is not None and seen_ct >= next_step:
                growth.append({"n_mols": int(next_step), "feature_cols": len(seen)})
                next_step = next(step_iter, None)
            if progress and (done % log_every == 0 or done == n_tasks):
                print(f"[featurize] {done}/{n_tasks} chunks | {seen_ct:,} molecules "
                      f"| {len(seen):,} features", flush=True)

    return _build_stream_report(doc_freq, total, np.asarray(per_row), n, growth)


def _build_stream_report(doc_freq, total, per_row, n_molecules, growth,
                         top_k=15) -> dict:
    feats = list(doc_freq.keys())
    dfq = np.array([doc_freq[f] for f in feats], dtype=np.int64)
    tot = np.array([total[f] for f in feats], dtype=np.int64)
    n_features = len(feats)
    nnz = int(dfq.sum())
    density = nnz / (n_molecules * n_features) if n_features else 0.0

    def _top(metric):
        idx = np.argsort(-metric)[:top_k]
        return pl.DataFrame({
            "feature": [feats[i] for i in idx],
            "molecules": [int(dfq[i]) for i in idx],
            "pct_mols": [round(100 * dfq[i] / n_molecules, 1) for i in idx],
            "total_count": [int(tot[i]) for i in idx],
        })

    fam_rows = []
    for fam in FAMILIES:
        idx = [i for i, f in enumerate(feats) if f.startswith(fam + "_")]
        if not idx:
            continue
        fdfq = dfq[idx]
        fam_rows.append({"family": fam, "features": len(idx),
                         "density_pct": round(100 * fdfq.sum() / (n_molecules * len(idx)), 3),
                         "avg_per_mol": round(float(fdfq.sum()) / n_molecules, 1),
                         "singleton_pct": round(100 * float((fdfq == 1).mean()), 1)})

    summary = pl.DataFrame({"metric": [
        "matrix density", "avg features / molecule", "median features / molecule",
        "features total", "singletons (in exactly 1 molecule)",
        "shared (in >= 2 molecules)", "common (in >= 1% of molecules)",
        "core (in >= 50% of molecules)",
    ], "value": [
        f"{100 * density:.3f}%",
        f"{per_row.mean():.1f}",
        f"{int(np.median(per_row))}",
        f"{n_features:,}",
        f"{int((dfq == 1).sum()):,}  ({100 * (dfq == 1).mean():.1f}%)",
        f"{int((dfq >= 2).sum()):,}  ({100 * (dfq >= 2).mean():.1f}%)",
        f"{int((dfq >= 0.01 * n_molecules).sum()):,}",
        f"{int((dfq >= 0.50 * n_molecules).sum()):,}",
    ]})

    vocab = pl.DataFrame({"feature": feats,
                          "molecules": dfq.tolist(),
                          "total_count": tot.tolist()}).sort("molecules", descending=True)

    return {
        "n_molecules": n_molecules, "n_features": n_features,
        "density_pct": round(100 * density, 3),
        "avg_per_mol": round(float(per_row.mean()), 1),
        "per_row": per_row, "per_col": dfq,
        "vocab": vocab, "summary": summary,
        "per_family": pl.DataFrame(fam_rows).sort("density_pct", descending=True),
        "top_by_molecules": _top(dfq), "top_by_count": _top(tot),
        "growth": pl.DataFrame(growth),
    }
