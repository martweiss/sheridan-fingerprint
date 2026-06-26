# sheridan_fingerprint

A faithful, test-validated reimplementation of the eight **physicochemical
topological descriptors** from Kearsley et al. (1996) — the "fuzzy" atom-pair
and topological-torsion fingerprints developed at Merck — as a simple
SMILES → [polars](https://pola.rs) featurizer built on
[RDKit](https://www.rdkit.org).

> Named for R. P. Sheridan, coauthor of both the Kearsley (1996) descriptor
> paper and the Bush & Sheridan (1993) PATTY atom-typer that powers the
> binding-property descriptors here.

---

## 1. What this is

Given a list of SMILES, it produces **count-based fingerprints**: one integer
column per unique structural feature, the counts being the number of times that
feature occurs in the molecule. These counts are the exact quantity the paper's
Carhart similarity index consumes.

The paper defines **8 descriptor families** — four atom-pair types and their
topological-torsion counterparts — each differing only in how atoms are *typed*:

|        | atom pair | topological torsion | atom typing |
|--------|-----------|---------------------|-------------|
| original (Carhart) | `ap` | `tt` | element, # heavy neighbours, # π electrons |
| binding property   | `bp` | `bt` | 7 PATTY classes (cation/anion/donor/acceptor/polar/hydrophobe/other) |
| hydrophobic (logP) | `hp` | `ht` | Klopman–Wang per-atom logP, bucketed |
| charge             | `cp` | `ct` | Gasteiger–Marsili partial charge, bucketed |

The "fuzzy" property descriptors (`bp`/`hp`/`cp`) see physicochemical
equivalences the element-specific originals miss — e.g. a carboxylate and a
tetrazole both read as "anion," so benzoic acid and phenyltetrazole look similar
under `bp` but not under `ap`.

**What it is *not*:** a similarity-search engine. It emits the descriptor count
vectors; computing the Carhart `SimAB` index, the A50 / enhancement merit
measures, or the combination / minimum-rank descriptors from the paper is left
to you (it's a few lines on top of the output). Descriptors are 2D / stereo-blind
by definition.

---

## 2. How it works

### Install
```bash
pip install -e .            # editable install -> `import sheridan_fingerprint` anywhere
pip install -e ".[dev]"     # ...plus pytest, to run the test suite
```

### Quickstart
```python
from sheridan_fingerprint import SheridanDescriptors

feat = SheridanDescriptors()                 # all 8 families, defaults
df = feat.transform(["OC(=O)c1ccccc1", "CN1CCC23..."])
# -> polars DataFrame: SMILES | AP_<key> | BP_<key> | ... | CT_<key>   (Int32 counts)
```

### Pipeline (per molecule, in `transform`)
1. **Parse & normalise** (`_prep`): `MolFromSmiles` → strip salts (largest
   fragment) → remove **all** hydrogens (incl. explicit `[H]`/`[2H]`) →
   canonical-SMILES round-trip. This makes features invariant to how H is
   written. (Optional `standardize=True` additionally neutralises charges and
   canonicalises tautomers — see options.)
2. **Type atoms** per family (Carhart / PATTY / Gasteiger-bucket / KW-logP-bucket).
3. **Enumerate features**: an atom pair is `type_i –(topological distance)– type_j`
   for every heavy-atom pair within `max_path_len`; a torsion is the typed
   sequence of every 4 consecutively-bonded atoms. Counts are accumulated.
4. **Assemble** a wide polars frame (one column per unique key, `fill_null(0)`),
   optionally pruned by `min_df`.

For the continuous properties (`hp`/`cp`), Kearsley's **overlapping 7-bucket**
scheme is used: every atom lands in a *lower* and an *upper* bucket, yielding
two descriptors per pair/torsion (`-0.33` → buckets 2 & 3, per the paper).
`cp`/`ct` additionally count polar hydrogens as atoms.

### Options (`SheridanDescriptors(...)`)
| arg | default | effect |
|-----|---------|--------|
| `descriptors` | all 8 | which families to compute, e.g. `("ap","bp","cp")` |
| `max_path_len` | `30` | max topological distance for pairs (matches RDKit) |
| `strip_salts` | `True` | keep largest fragment |
| `standardize` | `False` | neutralise charges + canonical tautomer (consistency on real data; slower) |
| `min_df` | `1` | **optional** noise filter: drop features in `< min_df` molecules. `1` = off |
| `allow_crippen_hp` | `False` | use RDKit Crippen logP for `hp`/`ht` instead of KW |

**`min_df` is optional.** The default of `1` keeps every feature (no-op). It is
applied *per `transform()` call* — not a persisted vocabulary — so re-running on
an expanded set just recomputes columns and never freezes the feature space.
Good for supervised ML; lossy for similarity search (it drops rare features).

### Scale note
The unfolded frame widens with chemical diversity (~1.7k columns at 30 diverse
drugs, still climbing). Throughput is ~1.2k mol/s (all 8). For large libraries,
`min_df` prunes the long tail, but the prune happens *after* the frame is built,
so it shrinks the output, not peak build memory.

### Validate
```bash
python validate.py     # KW logP table + the full pytest gate
pytest                 # 62 tests (tests/)
```

---

## 3. How the code and the literature line up

Every typing scheme traces to a specific paper. See
[`references/README.md`](references/README.md) for the per-paper guide and full
citations.

| Component | Code | Source | Notes |
|-----------|------|--------|-------|
| 8 descriptors, similarity index, bucket scheme, the whole design | `SheridanDescriptors` | **Kearsley et al. 1996**, *JCICS* 36, 118–127 | — |
| `ap`/`tt` atom typing (element / #nbrs / #π) | `_carhart_label`, `_num_pi_electrons` | **Carhart et al. 1985**, *JCICS* 25, 64–73 (pairs); **Nilakantan et al. 1987**, *JCICS* 27, 82–85 (torsions) | via RDKit† |
| `bp`/`bt` 7-class binding-property typing | `_BP_RULES`, `_bp_labels` | **Bush & Sheridan 1993** (PATTY), *JCICS* 33, 756–762 — Fig. 2 rules; Fig. 3 used for validation | — |
| `hp`/`ht` per-atom logP | `kw_logp`, `kw_atom_logp`, `_KW_FRAGMENTS` | **Klopman & Wang 1991** (CASE logP), *J. Comput. Chem.* 12, 1025–1032 — eq. (2) coefficients + Table I fragments | — |
| `cp`/`ct` partial charges | `_value_buckets` + RDKit `ComputeGasteigerCharges` | **Gasteiger & Marsili 1980**, *Tetrahedron* 36, 3219–3228 | via RDKit† |
| logP alternative (evaluated, **not used**) | — | **Meylan & Howard 1995**, *J. Pharm. Sci.* 84, 83–92 | rejected — not Klopman–Wang, partial table |

† Carhart/Nilakantan and Gasteiger are implemented *through* RDKit rather than
re-derived; `ap`/`tt` are proven equal to RDKit's native fingerprints (below).

### Fidelity & documented deviations
| family | status |
|--------|--------|
| `ap` / `tt` | **proven 1:1** with RDKit's native atom-pair / topological-torsion count fingerprints (full-multiset match across diverse molecules) |
| `bp` / `bt` | PATTY Fig-2 rules transcribed; heteroatom typing + the clear carbon→7 ("buried" C with ≥2 N/O) rule validated vs PATTY Fig-3. **Not reproduced:** dative nitro / N-oxide, azide, muscimol-type anion, imidazole-tautomer polar typing, and the fuzzy single-neg "C in a polar environment" → 7. The test suite logs every uncovered Fig-3 structure. |
| `hp` / `ht` | KW logP validated vs KW's own published values (5/6 exact, worst 0.30 < KW's s = 0.39; the remaining gap is triprolidine's untranscribed pyridine environment). ~20 OCR-degraded KW star fragments could not be transcribed → those environments fall back to element-level logP. |
| `cp` / `ct` | **not 1:1, and inherently cannot be.** Bucket scheme validated vs the paper; but Kearsley ran Gasteiger on a pH-7-ionised molecule with *fractional* formal charges (−½ per carboxylate O), which RDKit's integer-charge Gasteiger cannot reproduce, and no reference implementation exists to validate the composed keys against. |

The module docstring is the authoritative, always-current version of this table.

---

## Repo layout
```
src/sheridan_fingerprint/
    __init__.py            # public API façade
    descriptors.py         # the featurizer (standalone; KW logP inlined)
tests/test_descriptors.py  # 62 pytest tests
validate.py                # one-shot runner: KW logP table + pytest gate
pyproject.toml             # packaging (pip install -e .)
requirements.txt           # deps
references/                # per-paper guide mapping sources to code (README.md)
```

## References
1. Kearsley, Sallamack, Fluder, Andose, Mosley, Sheridan. *Chemical Similarity Using Physiochemical Property Descriptors.* J. Chem. Inf. Comput. Sci. **1996**, 36, 118–127.
2. Carhart, Smith, Venkataraghavan. *Atom Pairs as Molecular Features in Structure–Activity Studies.* J. Chem. Inf. Comput. Sci. **1985**, 25, 64–73.
3. Nilakantan, Bauman, Dixon, Venkataraghavan. *Topological Torsions.* J. Chem. Inf. Comput. Sci. **1987**, 27, 82–85.
4. Bush, Sheridan. *PATTY: A Programmable Atom Typer.* J. Chem. Inf. Comput. Sci. **1993**, 33, 756–762.
5. Klopman, Wang. *A CASE Approach to Calculation of Partition Coefficient.* J. Comput. Chem. **1991**, 12, 1025–1032.
6. Gasteiger, Marsili. *Iterative Partial Equalization of Orbital Electronegativity.* Tetrahedron **1980**, 36, 3219–3228.
7. Meylan, Howard. *Atom/Fragment Contribution Method for Estimating logP.* J. Pharm. Sci. **1995**, 84, 83–92. *(evaluated, not used)*
