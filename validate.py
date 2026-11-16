"""One-shot validation runner for the sheridan_fingerprint package.

Prints the Klopman-Wang logP reconstruction table (calc vs the predictions
published in the paper's Table III), then runs the pytest gate in tests/ and reports the result. Exit code
is non-zero if anything fails.

    python validate.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tests"))   # to import the test reference data

import pytest
from rdkit import Chem
from rdkit import RDLogger

from sheridan_fingerprint import kw_logp, kw_fragment_counts
from test_descriptors import KW_CASES, KW_TOL

RDLogger.DisableLog("rdApp.*")  # silence RDKit deprecation/info chatter


def kw_table() -> bool:
    print("=" * 70)
    print("Klopman-Wang 1991 logP  --  reconstruction vs published values")
    print("=" * 70)
    print(f"{'compound':18}{'calc':>8}{'KW':>7}{'diff':>7}  {'':2} fragments")
    print("-" * 70)
    all_ok = True
    worst = 0.0
    for name, smi, target in KW_CASES:
        mol = Chem.MolFromSmiles(smi)
        calc = kw_logp(mol)
        diff = calc - target
        worst = max(worst, abs(diff))
        ok = abs(diff) <= KW_TOL
        all_ok &= ok
        flag = "ok" if ok else "XX"
        print(f"{name:18}{calc:8.2f}{target:7.2f}{diff:+7.2f}  {flag:2} "
              f"{dict(kw_fragment_counts(mol))}")
    print("-" * 70)
    print(f"worst |diff| = {worst:.3f}   (tolerance = rounding of the published values = {KW_TOL})")
    print()
    return all_ok


def main() -> int:
    table_ok = kw_table()
    print("=" * 70)
    print("pytest gate  (tests/)")
    print("=" * 70)
    code = pytest.main(["-q", os.path.join(HERE, "tests")])
    print()
    print("=" * 70)
    passed = (code == 0) and table_ok
    print(f"RESULT: {'ALL PASS' if passed else 'FAILURES PRESENT'}")
    print("=" * 70)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
