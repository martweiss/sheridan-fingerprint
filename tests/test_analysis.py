"""Tests for sheridan_fingerprint.analysis (parallel featurisation + reports)."""
import os
import subprocess
import sys

from sheridan_fingerprint import analyze, density_report, featurize
from sheridan_fingerprint.analysis import _THREAD_VARS, _single_threaded_workers

SMILES = [
    "OC(=O)c1ccccc1", "CCO", "CCCC", "c1ccncc1", "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "NCCc1ccc(O)cc1", "CC(=O)Nc1ccccc1",
]


def test_import_does_not_pin_thread_pools():
    """Importing the package must not change the caller's threading: the
    one-thread-per-worker limit is for pool workers only (regression: the
    variables were set at import, leaving the user's polars/BLAS single-threaded
    for the whole session)."""
    env = {k: v for k, v in os.environ.items() if k not in _THREAD_VARS}
    code = ("import os, sheridan_fingerprint; "
            f"print([v for v in {_THREAD_VARS!r} if v in os.environ])")
    out = subprocess.run([sys.executable, "-c", code], env=env, check=True,
                         capture_output=True, text=True).stdout
    assert out.strip() == "[]"


def test_worker_thread_limit_is_scoped_and_respects_user_settings(monkeypatch):
    """Inside the pool context workers inherit a 1-thread limit; a value the
    user set wins; and nothing leaks into the parent afterwards."""
    monkeypatch.delenv("POLARS_MAX_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    with _single_threaded_workers():
        assert os.environ["POLARS_MAX_THREADS"] == "1"
        assert os.environ["OMP_NUM_THREADS"] == "4"
    assert "POLARS_MAX_THREADS" not in os.environ
    assert os.environ["OMP_NUM_THREADS"] == "4"


def test_parallel_featurize_matches_serial():
    """Chunked multi-process featurisation is an optimisation only: same rows,
    columns, dtypes and counts as the in-process path, in input order."""
    serial = featurize(SMILES, workers=1)
    parallel = featurize(SMILES, workers=2, chunk=3)
    assert parallel.schema == serial.schema
    assert parallel.equals(serial)


def test_streaming_analyze_matches_dense_report():
    """analyze() never builds the matrix, but must report the same statistics
    as density_report() on the dense frame."""
    dense = featurize(SMILES, workers=1)
    report = density_report(dense)
    stream = analyze(SMILES, workers=2, chunk=3)
    assert stream["n_molecules"] == len(SMILES)
    assert stream["n_features"] == dense.width - 1
    assert stream["summary"].equals(report["summary"])
    assert stream["per_family"].equals(report["per_family"])
