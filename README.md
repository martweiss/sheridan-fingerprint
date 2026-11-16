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
| binding property   | `bp` | `bt` | 7 PATTY classes (cation/anion/donor/acceptor/polar/hydrophobe/other), from the script in Kearsley's supplementary material |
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
2. **Prepare & type atoms.** As in the paper, a PATTY script first assigns every
   atom an *intermediate type* — binding class, hybridisation and formal charge
   at physiological pH — and each family is parsed from that prepared molecule
   (Carhart / PATTY class / Gasteiger-bucket / KW-logP-bucket). PATTY sees only
   heavy atoms and bond orders and drawn formal charges are ignored, so features
   do not depend on how protonation is drawn.
3. **Enumerate features**: an atom pair is `type_i –(topological distance)– type_j`
   for every heavy-atom pair within `max_path_len`; a torsion is the typed
   sequence of every 4 consecutively-bonded atoms. Counts are accumulated.
4. **Assemble** a wide polars frame (one column per unique key, `fill_null(0)`),
   optionally pruned by `min_df`.

For the continuous properties (`hp`/`cp`), Kearsley's **overlapping 7-bucket**
scheme is used: every atom lands in a *lower* and an *upper* bucket, yielding
two descriptors per pair/torsion (`-0.33` → buckets 2 & 3, per the paper).
`cp`/`ct` additionally count polar hydrogens as atoms — the hydrogens the
preparation step puts on heteroatoms (e.g. three on a primary amine, none on a
carboxylate).

### Options (`SheridanDescriptors(...)`)
| arg | default | effect |
|-----|---------|--------|
| `descriptors` | all 8 | which families to compute, e.g. `("ap","bp","cp")` |
| `max_path_len` | `None` | max topological distance for pairs. `None` keeps every pair, as in the paper; `30` matches RDKit's atom-pair fingerprint |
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
python validate.py     # KW logP table (paper's Table III) + the full pytest gate
pytest                 # 133 tests (tests/)
```

---

## 3. How the code and the literature line up

Every typing scheme traces to a specific paper; the [References](#references)
section at the end says what each paper supplies and how it is checked.

| Component | Code | Source | Notes |
|-----------|------|--------|-------|
| 8 descriptors, similarity index, bucket scheme, the whole design | `SheridanDescriptors` | **Kearsley et al. 1996**, *JCICS* 36, 118–127 | — |
| `ap`/`tt` atom typing (element / #nbrs / #π) | `_carhart_labels`, `_prepared_atoms` | **Carhart et al. 1985**, *JCICS* 25, 64–73 (pairs); **Nilakantan et al. 1987**, *JCICS* 27, 82–85 (torsions) | checked against Kearsley Fig. 1 and RDKit |
| `bp`/`bt` 7-class binding-property typing | `_BP_RULES`, `_bp_labels` | **Kearsley et al. 1996**, supplementary material — the PATTY script itself; **Bush & Sheridan 1993** (PATTY), *JCICS* 33, 756–762 — the language, and Fig. 3 for validation | checked against Kearsley Fig. 1–2 and Bush Fig. 3 |
| `hp`/`ht` per-atom logP | `kw_logp`, `kw_atom_logp`, `_KW_TABLE`, `_KW_FRAGMENT_COEFF` | **Klopman & Wang 1991** (CASE logP), *J. Comput. Chem.* 12, 1025–1032 — eq. (2) coefficients + Table I fragments; per-atom split from **Kearsley 1996** | checked against KW Table III |
| `cp`/`ct` partial charges | `_kearsley_charges`, `_peoe`, `_GM_PARAMS`, `_value_buckets` | **Gasteiger & Marsili 1980**, *Tetrahedron* 36, 3219–3228 — Table 1 parameters, eqs. 2 and 8–10; charge preparation from **Kearsley 1996** | checked against Gasteiger Table 2 |
| logP alternative (evaluated, **not used**) | — | **Meylan & Howard 1995**, *J. Pharm. Sci.* 84, 83–92 | rejected — not Klopman–Wang, partial table |


### Fidelity & documented deviations
| family | status |
|--------|--------|
| `ap` / `tt` | **Reproduce Kearsley's Fig. 1 exactly** (every descriptor and count for the paper's sample molecule). π electrons are counted on the Kekulé structure, as Carhart defines them, so a lone-pair-donating aromatic atom (pyrrole N, furan O, thiophene S) has none; where Kearsley's preparation fixes the representation the π count comes from the intermediate type (both carboxylate oxygens sp2; nitro, sulfonyl, phosphate, amidine and tetrazole atoms equivalent however drawn); uncommon elements share Carhart's generic type `Y`; a torsion is four *distinct* atoms, as Nilakantan specify; every atom pair counts. RDKit's native atom-pair / topological-torsion fingerprints follow other conventions — every aromatic atom has one π electron, π counts are as drawn, each 3-membered ring adds a closed `i-j-k-i` "torsion", pairs stop at 30 bonds — and the test suite shows a full-multiset match with RDKit wherever those do not apply, and pins each difference. |
| `bp` / `bt` | **Transcription of the PATTY script in Kearsley's supplementary material**, rule for rule (`_BP_RULES` carries each source line). Reproduces Kearsley Fig. 1 exactly, all 10 probe molecules of Kearsley Fig. 2, and 18 of the 20 structures of Bush & Sheridan Fig. 3 (heteroatom classes); the other two — sulfisoxazole and tenuazonic acid — are typed by rules of the 1993 script that the 1996 script dropped, and the test suite records both. Three rules (tetrazole, imidazole, enol–enone "resonant oxygens") are written to be independent of which Kekulé structure is drawn, where PATTY's pattern is not. |
| `hp` / `ht` | **Klopman–Wang eq. 2 with Table I transcribed in full**: the 8 element terms, 75 of the 76 star-centred fragments (28 of the 29 that carry a coefficient), and the two compound-type corrections. Reproduces **all 17 predictions of KW's Table III** to the printed precision (worst difference 0.005). Each atom's logP is its element term plus an equal share of every fragment it belongs to, as Kearsley describe. Points that rest on a reading: how a fragment's wavy "double (or conjugated)" bond is perceived (fixed for carbon centres by Table III and by the correlations in KW's Table II; untested for N–N heteroaromatics such as pyrazole and pyridazine, where the literal reading gives large terms); an atom takes the single most specific fragment that fits, open valencies being any atom; the amino-acid correction is applied to α-amino acids with a basic N. **Not reproduced:** fragment 32 (+1.453), which Table I prints identically to fragment 17 while the paper's worked example shows that environment contributes nothing; and the constant 0.259 and the compound corrections are not spread over atoms, so the per-atom values sum to the molecular logP less those terms. |
| `cp` / `ct` | **Kearsley's charge procedure, re-implemented.** The PATTY intermediate types give each atom its formal charge at physiological pH — fractional where a charge is shared (−½ per carboxylate O, +⅓ per guanidinium N, −¼ per tetrazole N …) — hydrogens are added to heteroatoms only, and Gasteiger–Marsili is run from those charges with the 1980 paper's parameters and six damped iterations; the implementation reproduces Gasteiger's Table 2 (methyl fluoride) to the published precision. **No reference values exist for the descriptors themselves**, and three points rest on a reading of the text: the hydrogen count of an atom with a fractional charge (taken from its hybridisation flag), carbons carrying no hydrogens in the calculation (the literal reading of "hydrogens are added to heteroatoms"), and elements absent from Gasteiger's Table 1 (P, B, Si, Se, metals), which keep their formal charge and exchange none, with a warning. A value exactly on a bucket boundary takes the bucket centred on it and the next one away from zero (the paper does not say). |

The module docstring is the authoritative, always-current version of this table.

---

## Repo layout
```
src/sheridan_fingerprint/
    __init__.py            # public API façade
    descriptors.py         # the featurizer (standalone; KW logP and Gasteiger charges inlined)
    analysis.py            # dataset-level helpers: parallel featurize, density / growth reports
tests/test_descriptors.py  # 129 pytest tests (descriptors)
tests/test_analysis.py     # 4 pytest tests (analysis helpers)
validate.py                # one-shot runner: KW logP table + pytest gate
pyproject.toml             # packaging (pip install -e .)
requirements.txt           # deps
papers/                    # the source PDFs, kept locally (git-ignored: paywalled articles)
```

## References

What each source supplies, where it surfaces in
`src/sheridan_fingerprint/descriptors.py`, and how the code is checked against
it. File names are those in the local `papers/` folder.

1. **Kearsley, Sallamack, Fluder, Andose, Mosley, Sheridan.** *Chemical Similarity Using Physiochemical Property Descriptors.* J. Chem. Inf. Comput. Sci. **1996**, 36, 118–127. (`kearsley.pdf`)
   **The paper this package implements.** Defines all eight descriptor families, the overlapping 7-bucket scheme for charge and logP, the preparation of the molecule (ionisation at physiological pH, hydrogens on heteroatoms), how a Klopman–Wang fragment value is split over atoms, the Carhart similarity index, and the A50 / enhancement merit measures. **Fig. 1** lists every `ap`/`bp`/`tt`/`bt` descriptor of a sample molecule and **Fig. 2** the binding classes of the ten probes; the test suite reproduces both. Its **supplementary material** is the PATTY script that gives each atom an intermediate type (binding class, hybridisation, pH-7 formal charge): `_BP_RULES` transcribes it and `_prepared_atoms` decodes it.
2. **Bush, Sheridan.** *PATTY: A Programmable Atom Typer and Language for Automatic Classification of Atoms in Molecular Databases.* J. Chem. Inf. Comput. Sci. **1993**, 33, 756–762. (`bush.pdf`)
   Defines the PATTY language and the seven binding-property classes. **Fig. 2** is the 1993 version of the script (the 1996 supplementary script, the one implemented, differs in a few rules); **Fig. 3** is a set of 20 labelled structures the typing is validated against.
3. **Carhart, Smith, Venkataraghavan.** *Atom Pairs as Molecular Features in Structure–Activity Studies: Definition and Applications.* J. Chem. Inf. Comput. Sci. **1985**, 25, 64–73. (`carhart.pdf`)
   Atom pairs (`ap`): atom type = element, number of non-hydrogen neighbours, number of π electrons ("the sum of the bond orders minus the number of neighbors"), with uncommon elements lumped as "Y". Implemented in `_carhart_labels`.
4. **Nilakantan, Bauman, Dixon, Venkataraghavan.** *Topological Torsion: A New Molecular Descriptor for SAR Applications.* J. Chem. Inf. Comput. Sci. **1987**, 27, 82–85. (`nilakantan.pdf`)
   Topological torsions (`tt`): four consecutively bonded, *distinct* non-hydrogen atoms. Implemented in `_torsion_paths`.
5. **Klopman, Wang.** *A Computer Automated Structure Evaluation (CASE) Approach to Calculation of Partition Coefficient.* J. Comput. Chem. **1991**, 12, 1025–1032. (`klopman.pdf`)
   Per-atom logP for `hp`/`ht`. **Eq. (2)** gives the coefficients (`ELEMENT_COEFF`, `_KW_FRAGMENT_COEFF`); **Table I** the star-centred fragments (`_KW_TABLE`); **Table II** (correlations between fragments) settles how conjugated bonds are perceived; **Table III** (17 predicted logP values) is the validation set, reproduced in full.
6. **Gasteiger, Marsili.** *Iterative Partial Equalization of Orbital Electronegativity — A Rapid Access to Atomic Charges.* Tetrahedron **1980**, 36, 3219–3228. (`gasteiger.pdf`)
   Partial charges for `cp`/`ct`. **Table 1** (parameters) and **eqs. 2, 8–10** (procedure) are implemented in `_GM_PARAMS` / `_peoe` and validated against the paper's **Table 2** (methyl fluoride). Run here on Kearsley's prepared molecule rather than through RDKit, whose Gasteiger cannot take fractional formal charges.
7. **Meylan, Howard.** *Atom/Fragment Contribution Method for Estimating Octanol–Water Partition Coefficients.* J. Pharm. Sci. **1995**, 84, 83–92. (`meylan.pdf`)
   **Evaluated, not used.** Considered as a logP source; rejected because it is a different method from the one Kearsley cite.

RDKit's native atom-pair and topological-torsion fingerprints serve as an
independent cross-check of `ap`/`tt`; the two differ only in the conventions
listed in the fidelity table above.
