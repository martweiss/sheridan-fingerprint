"""Pytest suite for sheridan_fingerprint (run via pytest, or validate.py).

Two groups:
  * KW logP      -- Klopman-Wang molecular logP vs the published values.
  * Descriptors  -- count correctness, PATTY bp typing, RDKit equivalence for
                    ap/tt, and the descriptor-construction invariants.
"""
import re
from collections import Counter
from math import comb

import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.AtomPairs import Pairs, Torsions

from sheridan_fingerprint import (
    SheridanDescriptors, kw_logp, kw_fragment_counts, kw_atom_logp,
)
from sheridan_fingerprint.descriptors import (  # internals, for white-box tests
    KW_CONST, _bp_labels, _carhart_label, _num_pi_electrons, _pairs, _torsions,
    _value_buckets,
)

# (name, SMILES, KW *predicted* logP).  Targets are KW's own model output
# (worked example + Table III); tolerance = KW's reported s = 0.39.
KW_CASES = [
    ("pipamazine",     "NC(=O)C1CCN(CCCN2c3ccccc3Sc3ccc(Cl)cc32)CC1", 4.69),
    ("haloperidol",    "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1", 4.85),
    ("indomethacin",   "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1", 3.88),
    ("phenylbutazone", "CCCCC1C(=O)N(c2ccccc2)N(c2ccccc2)C1=O", 3.05),
    ("lysergide",      "CCN(CC)C(=O)C1CN(C)C2Cc3c[nH]c4cccc(c34)C2=C1", 3.21),
    ("triprolidine",   "Cc1ccc(cc1)C(=CCN1CCCC1)c1ccccn1", 4.24),
]
KW_TOL = 0.4


# ---- helpers -------------------------------------------------------------
def _row_counts(df, i, prefix):
    return {c: df[c][i] for c in df.columns
            if c.startswith(prefix + "_") and df[c][i] > 0}


def _carhart_sim(ca, cb):
    keys = set(ca) | set(cb)
    num = sum(min(ca.get(k, 0), cb.get(k, 0)) for k in keys)
    den = 0.5 * (sum(ca.values()) + sum(cb.values()))
    return num / den if den else 0.0


# ---- KW logP -------------------------------------------------------------
@pytest.mark.parametrize("name,smi,target", KW_CASES, ids=[c[0] for c in KW_CASES])
def test_kw_logp_within_model_error(name, smi, target):
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None, f"{name}: SMILES failed to parse"
    assert abs(kw_logp(mol) - target) <= KW_TOL, \
        f"{name}: calc {kw_logp(mol):.2f} vs KW {target}"


# All KW cases except triprolidine have their fragments fully transcribed, so
# they must reproduce KW's published value *exactly*; the loose KW_TOL above
# would mask a fragment-SMARTS regression (e.g. the aryl C-F fragment, which the
# aromatic-fluoride in haloperidol depends on). triprolidine is off by 0.30 due
# to untranscribed pyridine-environment fragments and is excluded.
KW_EXACT = [c for c in KW_CASES if c[0] != "triprolidine"]


@pytest.mark.parametrize("name,smi,target", KW_EXACT, ids=[c[0] for c in KW_EXACT])
def test_kw_logp_exact_where_fully_transcribed(name, smi, target):
    calc = kw_logp(Chem.MolFromSmiles(smi))
    assert abs(calc - target) < 0.01, f"{name}: calc {calc:.3f} vs KW {target}"


def test_pipamazine_exact_breakdown():
    """Reproduces Klopman-Wang's published decomposition for pipamazine:
    fragment 53 only, logP 4.69."""
    mol = Chem.MolFromSmiles("NC(=O)C1CCN(CCCN2c3ccccc3Sc3ccc(Cl)cc32)CC1")
    assert dict(kw_fragment_counts(mol)) == {53: 1}
    assert abs(kw_logp(mol) - 4.69) < 0.01


def test_atom_logp_sums_to_molecular():
    """Per-atom logP values sum to the molecular logP less the constant
    (acetanilide has no compound correction)."""
    mol = Chem.MolFromSmiles("CC(=O)Nc1ccccc1")  # acetanilide -> amide (f53)
    per_atom = kw_atom_logp(mol)
    assert abs(sum(per_atom.values()) - (kw_logp(mol) - KW_CONST)) < 1e-9


# ---- descriptor correctness ---------------------------------------------
def test_transform_shape_and_smiles_column():
    df = SheridanDescriptors().transform(["CCO", "c1ccccc1"])
    assert df.height == 2
    assert df.columns[0] == "SMILES"
    assert df["SMILES"].to_list() == ["CCO", "c1ccccc1"]


def test_ap_counts_all_heavy_pairs_within_range():
    """ap is count-based over every heavy-atom pair; for a small molecule all
    pairwise distances are <= max_path_len, so the counts sum to C(n_heavy, 2)."""
    df = SheridanDescriptors(descriptors=("ap",)).transform(["OC(=O)c1ccccc1"])
    total = sum(df[c][0] for c in df.columns if c.startswith("AP_"))
    assert total == comb(9, 2)  # benzoic acid: 9 heavy atoms -> 36 pairs


def test_bp_amine_cation_and_carboxyl_anion():
    """PATTY typing: a basic amine N is a cation (1); both carboxyl O's are
    anions (2). These are the assignments that make benzoic acid ~ tetrazole."""
    tyr = Chem.MolFromSmiles("NCCc1ccc(O)cc1")          # amine N at idx 0
    assert _bp_labels(tyr)[0] == "1"
    ba = Chem.MolFromSmiles("OC(=O)c1ccccc1")
    labels = _bp_labels(ba)
    o_idx = [a.GetIdx() for a in ba.GetAtoms() if a.GetAtomicNum() == 8]
    assert all(labels[i] == "2" for i in o_idx)


def test_bp_buried_carbons_are_other():
    """sp2/sp carbon flanked by >=2 N/O ('buried' flat carbon) -> type 7, per
    PATTY's 'flat carbon surrounded by >1 neg atoms' rule. Ketone (one O) and
    sp3 acetal (two O but sp3) must stay hydrophobe 6 -- the rule is specific."""
    def carbon_labels(smi):
        m = Chem.MolFromSmiles(smi)
        lbl = _bp_labels(m)
        return [lbl[a.GetIdx()] for a in m.GetAtoms() if a.GetAtomicNum() == 6]

    for smi in ("OC(=O)c1ccccc1", "NC(=N)N", "CC(=O)NC"):  # carboxyl, guanidine, amide
        assert "7" in carbon_labels(smi), smi
    assert "7" not in carbon_labels("CC(=O)C")     # ketone C: only 1 neg -> 6
    assert "7" not in carbon_labels("COC(C)OC")    # acetal C: 2 O but sp3 -> 6


def test_bp_tetrazole_nitrogens_are_anions():
    """All four tetrazole nitrogens type as anion (2) -- the equivalence that
    makes phenyltetrazole resemble benzoic acid."""
    m = Chem.MolFromSmiles("c1ccc(-c2nnn[nH]2)cc1")
    lbl = _bp_labels(m)
    assert sorted(lbl[a.GetIdx()] for a in m.GetAtoms()
                  if a.GetAtomicNum() == 7) == ["2", "2", "2", "2"]


def test_fuzzy_bp_sees_anion_equivalence_ap_misses():
    """The paper's thesis: benzoic acid and phenyltetrazole (both anions) look
    far more similar under the fuzzy bp descriptor than under ap."""
    df = SheridanDescriptors(descriptors=("ap", "bp")).transform(
        ["OC(=O)c1ccccc1", "c1ccc(-c2nnn[nH]2)cc1"])
    sim_ap = _carhart_sim(_row_counts(df, 0, "AP"), _row_counts(df, 1, "AP"))
    sim_bp = _carhart_sim(_row_counts(df, 0, "BP"), _row_counts(df, 1, "BP"))
    assert sim_bp > sim_ap


def test_all_eight_families_present():
    df = SheridanDescriptors().transform(["NCCc1ccc(O)cc1C(=O)O"])
    fams = {c.split("_")[0] for c in df.columns if c != "SMILES"}
    assert fams == {"AP", "BP", "HP", "CP", "TT", "BT", "HT", "CT"}


# ---- PATTY bp typing vs Bush & Sheridan 1993, Fig. 3 ---------------------
# Expected values are heteroatom (non-carbon) bp-class histograms, from the
# PATTY Fig. 2 rules and cross-checked against Fig. 3. Carbons are excluded
# (mostly class 6) so the assertions track the meaningful heteroatom typing.
def _bp_hetero_hist(smi):
    m = Chem.MolFromSmiles(smi)
    lbl = _bp_labels(m)
    return dict(Counter(lbl[a.GetIdx()] for a in m.GetAtoms()
                        if a.GetAtomicNum() != 6))


# Cleanly typed by the implemented rules; together cover cation, anion, donor,
# acceptor, hydrophobe, and other. (Polar (5) is exercised by
# test_bp_hydroxyl_is_polar -- sulfisoxazole's acidic sulfonamide is anion, not
# polar, per Fig. 3.)
FIG3_CLEAN = [
    ("arginine",      "NC(=N)NCCCC(N)C(=O)O",               {"1": 4, "2": 2}),
    ("xylazine",      "Cc1cccc(C)c1NC1=NCCCS1",             {"1": 2, "6": 1}),
    # acidic aryl-heteroaryl sulfonamide: Fig. 3 labels both sulfonyl O's and the
    # N-H "2" (deprotonated at pH 7); aniline N donor (3), isoxazole O/N acceptor
    # (4), S other (7).
    ("sulfisoxazole", "Cc1c(C)c(NS(=O)(=O)c2ccc(N)cc2)on1", {"2": 3, "3": 1, "4": 2, "7": 1}),
]

# The remaining Fig-3 structures, each with the PATTY rule not implemented for
# it. Coverage ledger: FIG3_CLEAN + FIG3_DEVIATIONS enumerate all 20 structures.
FIG3_DEVIATIONS = {
    "carbosone":       "arsonate (As oxo-acid) anion oxygens",
    "chloramphenicol": "nitro oxygen typing (we set nitro N=7, not its O's)",
    "citrinin":        "quinone-methide / vinylogous acid",
    "cyclophosphamide": "phosphoramide N typing",
    "cytidine":        "no-H ring nitrogen subtlety",
    "diazepam":        "tertiary (no-H) lactam nitrogen",
    "diazinon":        "phosphorothioate P=S",
    "isometamidium":   "fused aromatic amidinium (complex)",
    "methazolamide":   "thiadiazole + acylimine subtlety",
    "methotrexate":    "pteridine/diaminopyrimidine ring-N polar(5) rule",
    "minoxidil":       "aromatic N-oxide",
    "muscimol":        "isoxazol-3-ol -> anion (muscimol-type anion rule)",
    "oxfendazole":     "sulfoxide O / benzimidazole tautomer",
    "pyridoxal-5-P":   "phosphate =O as 3rd anion; aldehyde O as polar(5)",
    "tenuazonic-acid": "tetramic-acid enol -> anion",
    "trimethaphan":    "sulfonium S+",
    "vinbarbital":     "barbiturate imide/enol typing",
}


@pytest.mark.parametrize("name,smi,expected", FIG3_CLEAN, ids=[c[0] for c in FIG3_CLEAN])
def test_patty_fig3_heteroatom_typing(name, smi, expected):
    assert _bp_hetero_hist(smi) == expected


def test_fig3_coverage_ledger():
    """The clean and deviation lists must jointly cover all 20 Fig-3 structures
    with no overlap, so no structure is silently dropped."""
    clean = {c[0] for c in FIG3_CLEAN}
    assert clean.isdisjoint(FIG3_DEVIATIONS)
    assert len(clean) + len(FIG3_DEVIATIONS) == 20


def test_bp_hydroxyl_is_polar():
    """A hydroxyl oxygen is simultaneously donor and acceptor -> polar (5)
    (PATTY: 'Type 5 polar ... e.g. hydroxyl oxygen'). Covers class 5, which the
    Fig-3 clean set no longer exercises."""
    for smi in ("CCO", "OCc1ccccc1", "Oc1ccccc1"):  # alcohol, benzyl alcohol, phenol
        m = Chem.MolFromSmiles(smi)
        o = next(a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 8)
        assert _bp_labels(m)[o] == "5", smi


def test_bp_acidic_aryl_sulfonamide_is_anion():
    """An aryl sulfonamide whose N-H sits on an sp2/aromatic ring is acidic and
    deprotonates at pH 7: both sulfonyl O's and the N type as anion (2), per
    PATTY's 'ar-S(=O)(=O)-N&x2-sp2 -> 7 2 2 2'. Primary (-SO2NH2) sulfonamides
    keep the polar (5) N."""
    m = Chem.MolFromSmiles("Cc1c(C)c(NS(=O)(=O)c2ccc(N)cc2)on1")  # sulfisoxazole
    lbl = _bp_labels(m)
    s = next(a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 16)
    sa = m.GetAtomWithIdx(s)
    assert lbl[s] == "7"                                                       # S -> other
    assert all(lbl[n.GetIdx()] == "2" for n in sa.GetNeighbors()              # sulfonyl O's -> anion
               if n.GetAtomicNum() == 8)
    assert next(lbl[n.GetIdx()] for n in sa.GetNeighbors()                     # sulfonamide N -> anion
                if n.GetAtomicNum() == 7) == "2"
    prim = Chem.MolFromSmiles("Nc1ccc(S(=O)(=O)N)cc1")  # sulfanilamide (primary)
    pn = next(a.GetIdx() for a in prim.GetAtoms() if a.GetAtomicNum() == 7
              and any(nb.GetAtomicNum() == 16 for nb in a.GetNeighbors()))
    assert _bp_labels(prim)[pn] == "5"


# ---- regression tests for the three bugs Fig-3 surfaced ------------------
def test_amidine_nitrogens_are_cations():
    """Both nitrogens of an amidine type as cation (the imine nitrogen is NX2)."""
    m = Chem.MolFromSmiles("CC(=N)N")  # acetamidine
    lbl = _bp_labels(m)
    assert sorted(lbl[a.GetIdx()] for a in m.GetAtoms()
                  if a.GetAtomicNum() == 7) == ["1", "1"]


def test_imine_nitrogen_is_acceptor():
    """A Schiff-base =N- is an acceptor (4), not the default donor (PATTY:
    '-N= are acceptors')."""
    m = Chem.MolFromSmiles("CC=NC")  # N-methylethanimine
    n = next(a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 7)
    assert _bp_labels(m)[n] == "4"


def test_sulfone_and_phosphate_central_atoms_are_other():
    """Central atom of sulfones/phosphates -> type 7, not the default hydrophobe
    (PATTY text: 'the central atom of sulfones, phosphates, etc.')."""
    ms = Chem.MolFromSmiles("CS(=O)(=O)N")  # methanesulfonamide
    s = next(a.GetIdx() for a in ms.GetAtoms() if a.GetAtomicNum() == 16)
    assert _bp_labels(ms)[s] == "7"
    mp = Chem.MolFromSmiles("OP(=O)(O)O")   # phosphoric acid
    p = next(a.GetIdx() for a in mp.GetAtoms() if a.GetAtomicNum() == 15)
    assert _bp_labels(mp)[p] == "7"


# ---- ap / tt are 1:1 with RDKit's native Carhart/Nilakantan fingerprints --
# Diverse probes: acid, alcohol, alkane, pyridine, ibuprofen, caffeine, morphine,
# plus protonated unsaturated atoms (=[NH2+], =[OH+]) that carry explicit H -- the
# pi-electron count must match RDKit there -- and a chain longer than the
# distance cap so the cap is exercised on both sides.
RDKIT_CMP = [
    "OC(=O)c1ccccc1", "CCO", "CCCC", "c1ccncc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5",  # morphine
    "NC(=[NH2+])NCCCC[NH3+]", "CCCC(=[NH2+])N", "CC(=[OH+])C",  # explicit-H pi atoms
    "C" * 40,  # span > max_path_len (30): distance cap must agree with RDKit
]


def test_carhart_typing_is_rdkit_atom_code():
    """Our Carhart label partitions atoms identically to RDKit's atom-pair atom
    code: a bijection between our labels and RDKit's integer codes."""
    fwd, rev = {}, {}
    for smi in RDKIT_CMP:
        for a in Chem.MolFromSmiles(smi).GetAtoms():
            ml, rc = _carhart_label(a), rdMolDescriptors.GetAtomPairAtomCode(a)
            assert fwd.setdefault(ml, rc) == rc, f"{ml} -> two codes"
            assert rev.setdefault(rc, ml) == ml, f"code {rc} -> two labels"


# Full-multiset comparison: parse our real _pairs/_torsions string keys back to
# (element, #nbrs, #pi) tuples and compare to RDKit's fingerprints decoded via
# ExplainPairScore/ExplainPathScore. Canonical end/direction order is applied to
# BOTH sides (RDKit orders ends by integer code, we by label string).
_LABEL_RE = re.compile(r"([A-Z][a-z]?)(\d+)\.(\d+)$")


def _parse_label(s):
    g = _LABEL_RE.match(s)
    return (g.group(1), int(g.group(2)), int(g.group(3)))


def _mine_ap_multiset(m):
    lbl = [_carhart_label(a) for a in m.GetAtoms()]
    out = Counter()
    for key, n in _pairs(m, lbl, list(range(m.GetNumAtoms())), 30).items():
        lo, d, hi = key.split("-")
        out[(tuple(sorted((_parse_label(lo), _parse_label(hi)))), int(d))] += n
    return out


def _rdkit_ap_multiset(m):
    out = Counter()
    for code, n in rdMolDescriptors.GetAtomPairFingerprint(m).GetNonzeroElements().items():
        ta, d, tb = Pairs.ExplainPairScore(code)
        out[(tuple(sorted((ta, tb))), d)] += n
    return out


def _mine_tt_multiset(m):
    lbl = [_carhart_label(a) for a in m.GetAtoms()]
    out = Counter()
    for key, n in _torsions(m, lbl, list(range(m.GetNumAtoms()))).items():
        seq = tuple(_parse_label(p) for p in key.split("-"))
        out[min(seq, seq[::-1])] += n
    return out


def _rdkit_tt_multiset(m):
    out = Counter()
    for code, n in rdMolDescriptors.GetTopologicalTorsionFingerprint(m).GetNonzeroElements().items():
        seq = tuple(Torsions.ExplainPathScore(code))
        out[min(seq, seq[::-1])] += n
    return out


def test_pi_electrons_exclude_explicit_hydrogens():
    """pi count = bond-order excess to heavy neighbours; explicit (bracket) H
    must not inflate it. A protonated imine/amidinium =[NH2+] has one pi bond,
    not three (regression: GetExplicitValence counts bracket H, GetDegree omits
    them)."""
    m = Chem.MolFromSmiles("CC(=[NH2+])N")  # acetamidinium
    n = next(a for a in m.GetAtoms()
             if a.GetAtomicNum() == 7 and any(b.GetBondType() == Chem.BondType.DOUBLE
                                              for b in a.GetBonds()))
    assert _num_pi_electrons(n) == 1
    # neutral aldehyde C (implicit H) is unaffected: one pi bond
    ald = Chem.MolFromSmiles("CC=O")
    c = next(a for a in ald.GetAtoms() if a.GetAtomicNum() == 6 and a.GetTotalNumHs() == 1)
    assert _num_pi_electrons(c) == 1


@pytest.mark.parametrize("smi", RDKIT_CMP)
def test_ap_equals_rdkit_full_multiset(smi):
    """ap equals RDKit's GetAtomPairFingerprint as a FULL multiset of
    ((typeA, typeB), distance) features -- exact, not just totals."""
    m = Chem.MolFromSmiles(smi)
    assert _mine_ap_multiset(m) == _rdkit_ap_multiset(m)


@pytest.mark.parametrize("smi", RDKIT_CMP)
def test_tt_equals_rdkit_full_multiset(smi):
    """tt equals RDKit's GetTopologicalTorsionFingerprint as a FULL multiset of
    (typeI, typeJ, typeK, typeM) features."""
    m = Chem.MolFromSmiles(smi)
    assert _mine_tt_multiset(m) == _rdkit_tt_multiset(m)


# ---- engine, dual-bucket, and robustness invariants ----------------------
def test_torsion_engine_hand_counts():
    """A topological torsion is a chain of 4 consecutively-bonded atoms."""
    feat = SheridanDescriptors(descriptors=("tt",))
    df = feat.transform(["CCCC"])  # n-butane: exactly one 4-atom chain
    assert sum(df[c][0] for c in df.columns if c.startswith("TT_")) == 1
    df = feat.transform(["CCC"])   # propane: no 4-atom chain
    assert [c for c in df.columns if c.startswith("TT_")] == []


def test_cp_dual_bucket_doubles_pairs_and_counts_polar_h():
    """cp emits two descriptors (lower+upper bucket) per atom pair and counts
    polar H as atoms. Ethanol = 3 heavy + 1 hydroxyl H = 4 atoms -> 2*C(4,2)."""
    df = SheridanDescriptors(descriptors=("cp",)).transform(["CCO"])
    assert sum(df[c][0] for c in df.columns if c.startswith("CP_")) == 2 * comb(4, 2)


def test_canonical_smiles_invariance():
    """The same molecule written three ways gives identical feature vectors
    (transform canonicalises first) -- guards against atom-order dependence."""
    df = SheridanDescriptors().transform(
        ["OC(=O)c1ccccc1", "c1ccccc1C(=O)O", "OC(=O)C1=CC=CC=C1"])
    feat_cols = [c for c in df.columns if c != "SMILES"]
    row0 = [df[c][0] for c in feat_cols]
    assert [df[c][1] for c in feat_cols] == row0
    assert [df[c][2] for c in feat_cols] == row0


def test_salt_stripping_keeps_largest_fragment():
    """A salt reduces to its largest organic fragment -> identical to the parent."""
    parent = SheridanDescriptors().transform(["OC(=O)c1ccccc1"])
    salt = SheridanDescriptors().transform(["OC(=O)c1ccccc1.[Na+].[Cl-]"])
    assert set(parent.columns) == set(salt.columns)
    assert salt["SMILES"][0] == parent["SMILES"][0]
    for c in (c for c in parent.columns if c != "SMILES"):
        assert salt[c][0] == parent[c][0]


def test_explicit_hydrogen_invariance():
    """Explicit [H]/[2H] in a SMILES must not change features (hydrogens are
    stripped and the molecule reparsed before typing)."""
    feat = SheridanDescriptors()
    for explicit, plain in [("[2H]C(Cl)(Cl)Cl", "ClC(Cl)Cl"),
                            ("[H]OC(=O)c1ccccc1", "OC(=O)c1ccccc1"),
                            ("[2H]c1ccccc1", "c1ccccc1")]:
        a, b = feat.transform([explicit]), feat.transform([plain])
        assert set(a.columns) == set(b.columns), explicit
        for c in (col for col in a.columns if col != "SMILES"):
            assert a[c][0] == b[c][0], f"{explicit}: {c} differs"


def test_standardize_normalizes_protonation_and_tautomers():
    """standardize=True neutralises charges and canonicalises tautomers, so
    protonation/tautomer variants give identical features; without it they
    differ (asserted too)."""
    feat = SheridanDescriptors(standardize=True)
    for a, b in [("CC(=O)O", "CC(=O)[O-]"),            # acid vs carboxylate
                 ("CC(=O)CC(=O)C", "CC(O)=CC(=O)C")]:  # keto vs enol
        da, db = feat.transform([a]), feat.transform([b])
        assert set(da.columns) == set(db.columns), (a, b)
        for c in (col for col in da.columns if col != "SMILES"):
            assert da[c][0] == db[c][0], f"{a} vs {b}: {c} differs"
    # default (standardize=False) leaves the protonation states distinct
    plain = SheridanDescriptors()
    assert (plain.transform(["CC(=O)O"])["SMILES"][0]
            != plain.transform(["CC(=O)[O-]"])["SMILES"][0])


def test_min_df_drops_rare_features():
    """min_df=K prunes feature columns present in <K molecules (document
    frequency), per transform() call -- no persisted vocabulary. Only ethanol
    has an O, so its O-containing ap features (df=1) drop at min_df=2 while the
    C-C features shared across all three survive."""
    smis = ["CCO", "CCC", "CCCC"]
    full = SheridanDescriptors(descriptors=("ap",), min_df=1).transform(smis)
    pruned = SheridanDescriptors(descriptors=("ap",), min_df=2).transform(smis)
    assert pruned.width < full.width
    assert any("O" in c for c in full.columns)        # O features present at df>=1
    assert not any("O" in c for c in pruned.columns)  # dropped at min_df=2
    assert pruned.width > 1                            # shared C-C features survive
    with pytest.raises(ValueError):
        SheridanDescriptors(min_df=0)


def test_value_buckets_match_kearsley_spec():
    """The overlapping 7-bucket scheme that BOTH cp and ct depend on, vs
    Kearsley's spec. The paper's literal worked example: charge -0.33 lands in
    lower bucket 2, upper bucket 3."""
    assert _value_buckets(-0.33) == (2, 3)   # paper's worked example
    assert _value_buckets(-1.00) == (1, 1)
    assert _value_buckets(-0.60) == (1, 2)
    assert _value_buckets(-0.10) == (3, 4)
    assert _value_buckets(0.10) == (4, 5)
    assert _value_buckets(0.40) == (5, 6)
    assert _value_buckets(0.80) == (7, 7)


def test_ct_dual_bucket_torsions():
    """ct = dual-bucket topological torsions over heavy atoms + polar H."""
    feat = SheridanDescriptors(descriptors=("ct",))
    # n-butane: one 4-atom chain, no polar H -> 1 torsion x 2 buckets = 2
    df = feat.transform(["CCCC"])
    assert sum(df[c][0] for c in df.columns if c.startswith("CT_")) == 2
    # ethanol: C-C-O-H(polar) is a 4-atom chain -> confirms polar H participates
    df = feat.transform(["CCO"])
    assert sum(df[c][0] for c in df.columns if c.startswith("CT_")) == 2
    # propane: no 4-atom chain -> no ct
    df = feat.transform(["CCC"])
    assert [c for c in df.columns if c.startswith("CT_")] == []
