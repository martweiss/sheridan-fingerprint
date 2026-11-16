"""Pytest suite for sheridan_fingerprint (run via pytest, or validate.py).

Two groups:
  * KW logP      -- Klopman-Wang molecular logP vs the paper's Table III.
  * Descriptors  -- the paper's own worked example (Kearsley Fig. 1), PATTY bp
                    typing vs the published figures, ap/tt vs RDKit, and the
                    descriptor-construction invariants.
"""
import re
from collections import Counter
from math import comb

import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.AtomPairs import Pairs, Torsions, Utils

from sheridan_fingerprint import (
    SheridanDescriptors, kw_logp, kw_fragment_counts, kw_atom_logp,
)
from sheridan_fingerprint.descriptors import (  # internals, for white-box tests
    ELEMENT_COEFF, KW_CONST, _GM_H_CATION, _GM_PARAMS, _KW_FRAGMENT_COEFF,
    _bp_labels, _carhart_labels, _kearsley_charges, _kw_fragment_assignment,
    _num_pi_electrons, _pairs, _patty_types, _peoe, _prepared_atoms, _torsions,
    _value_buckets,
)

# Klopman & Wang 1991, Table III: the model's own predictions for 17 drugs it
# was not trained on -- (name, SMILES, predicted logP). The paper prints two
# decimals, so the tolerance is that rounding. The paper's names
# "Direnzepin" and "Isothazine" are pirenzepine and ethopropazine.
KW_CASES = [
    ("methopromazine",    "COc1ccc2Sc3ccccc3N(CCCN(C)C)c2c1", 4.28),
    ("trimeprazine",      "CC(CN(C)C)CN1c2ccccc2Sc2ccccc12", 4.76),
    ("propicillin",       "CCC(Oc1ccccc1)C(=O)NC1C(=O)N2C1SC(C)(C)C2C(=O)O", 1.85),
    ("indomethacin",      "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1", 3.88),
    ("phenylbutazone",    "CCCCC1C(=O)N(c2ccccc2)N(c2ccccc2)C1=O", 3.05),
    ("dicloxacillin",     "Cc1onc(-c2c(Cl)cccc2Cl)c1C(=O)NC1C(=O)N2C1SC(C)(C)C2C(=O)O", 2.34),
    ("cloxacillin",       "Cc1onc(-c2ccccc2Cl)c1C(=O)NC1C(=O)N2C1SC(C)(C)C2C(=O)O", 1.73),
    ("triprolidine",      "Cc1ccc(cc1)C(=CCN1CCCC1)c1ccccn1", 4.24),
    ("azaperone",         "O=C(CCCN1CCN(CC1)c1ccccn1)c1ccc(F)cc1", 3.05),
    ("pirenzepine",       "CN1CCN(CC1)CC(=O)N1c2ccccc2C(=O)Nc2cccnc12", 0.66),
    ("ethopropazine",     "CCN(CC)C(C)CN1c2ccccc2Sc2ccccc12", 5.08),
    ("methotrimeprazine", "COc1ccc2Sc3ccccc3N(CC(C)CN(C)C)c2c1", 4.60),
    ("aminopromazine",    "CN(C)CC(CN1c2ccccc2Sc2ccccc12)N(C)C", 4.18),
    ("lysergide",         "CCN(CC)C(=O)C1CN(C)C2Cc3c[nH]c4cccc(c34)C2=C1", 3.21),
    ("pipamazine",        "NC(=O)C1CCN(CCCN2c3ccccc3Sc3ccc(Cl)cc32)CC1", 4.69),
    ("periciazine",       "N#Cc1ccc2Sc3ccccc3N(CCCN3CCC(O)CC3)c2c1", 3.88),
    ("haloperidol",       "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1", 4.85),
]
KW_TOL = 0.01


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
def test_kw_logp_reproduces_table_iii(name, smi, target):
    """Every prediction the paper publishes is reproduced to its printed
    precision. Together these fix the eq. 2 coefficients and the reading of
    Table I: which fragment an amide, acid, ketone, aryl ether, aryl fluoride,
    isoxazole and pyridine carbon belongs to, and that an aryl C-N, C-S or
    C-Cl, a nitrile and a penicillin's N-C-COOH contribute nothing."""
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None, f"{name}: SMILES failed to parse"
    assert abs(kw_logp(mol) - target) <= KW_TOL, \
        f"{name}: calc {kw_logp(mol):.3f} vs KW {target}"


def _kw_fragments(smi):
    """Table I fragment number of every atom that is the centre of one."""
    m = Chem.MolFromSmiles(smi)
    return sorted(fid for fid, _coeff in _kw_fragment_assignment(m).values())


def test_kw_conjugated_partner_follows_the_paper():
    """Which neighbour a fragment's wavy ("double or conjugated") bond points
    to is fixed by the paper's own numbers. Both carbons next to a pyridine N
    are fragment 12 (triprolidine: 2 x -0.150); with an amine on that carbon it
    is 46 (azaperone, pirenzepine). Table II reports fragments 16 and 40
    perfectly correlated, and 18 with 28 and 38: the aryl carbon on a P=O is
    16 (P~C), on a sulfonyl is 18 (S~C) -- a single bond to an unsaturated
    heteroatom counts as conjugated."""
    assert _kw_fragments("c1ccncc1") == [12, 12]
    assert _kw_fragments("Nc1ccccn1") == [12, 46]
    assert _kw_fragments("O=P(c1ccccc1)(c1ccccc1)c1ccccc1") == [16, 16, 16, 37, 40]
    assert _kw_fragments("NS(=O)(=O)c1ccccc1") == [18, 28, 38, 38, 68]


def test_kw_most_specific_fragment_claims_the_centre():
    """An atom is the centre of one fragment -- the one that describes most of
    its neighbours -- so an amide carbon is 53, not also the plain carbonyl 14
    (pipamazine: f53 = 1 and no f14), and a fragment the regression dropped
    still takes its centre: a 2-chloropyridine carbon is 50, not 12."""
    assert _kw_fragments("CC(C)=O") == [14]
    assert _kw_fragments("CC(N)=O") == [53]
    assert _kw_fragments("NC(N)=O") == [77]
    assert _kw_fragments("COC(N)=O") == [79]
    assert _kw_fragments("Clc1ccccn1") == [12, 50]
    assert dict(kw_fragment_counts(Chem.MolFromSmiles("Clc1ccccn1"))) == {12: 1}


def test_kw_unsaturated_neighbour_marks():
    """Table I distinguishes a neighbour that is itself unsaturated (drawn
    'N~~~', 'S~~~'): a sulfonamide N is 28, a sulfenamide N 27; a carbon
    between two ring nitrogens is 47, one with a saturated N beside it 46."""
    assert 28 in _kw_fragments("CNS(C)(=O)=O")
    assert 27 in _kw_fragments("CNSC")
    assert 47 in _kw_fragments("c1cncnc1")
    assert 46 in _kw_fragments("c1c[nH]cn1")


def test_kw_dative_bonds_read_as_double():
    """A nitro group drawn charge-separated is the same group: both oxygens
    are 'O~N' (36) and the nitrogen 'N(~O)(~O)' (66)."""
    assert _kw_fragments("C[N+](=O)[O-]") == [36, 36, 66]


def test_kw_amino_acid_correction_needs_a_basic_nitrogen():
    """Parameter 88 corrects the 'zwitterionic character' of amino acids. An
    acylated nitrogen is not basic: KW's own penicillin predictions (Table
    III) carry no such term."""
    def has_f88(smi):
        m = Chem.MolFromSmiles(smi)
        counts = kw_fragment_counts(m)
        fragments = sum(n * _KW_FRAGMENT_COEFF[fid] for fid, n in counts.items())
        elements = sum(ELEMENT_COEFF.get(a.GetAtomicNum(), 0.0) for a in m.GetAtoms())
        return kw_logp(m) - KW_CONST - elements - fragments == pytest.approx(-2.180)

    assert has_f88("NCC(=O)O")                 # glycine
    assert has_f88("NC(Cc1ccccc1)C(=O)O")      # phenylalanine
    assert not has_f88("CC(=O)NCC(=O)O")       # N-acetylglycine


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


# ---- Kearsley 1996, Fig. 1: the paper's worked example --------------------
# Fig. 1 parses 3-methyl-4-pyridone into every ap, bp, tt and bt descriptor,
# with frequencies. Transcribed in the paper's notation: "CX3." is a carbon
# with 3 non-hydrogen neighbours and one pi electron (the dot); "(n)" is the
# separation in bonds. The ring N-H is "NX2", no dot: counted on the Kekule
# structure it has no pi electron.
FIG1_SMILES = "O=C1C(C)=CNC=C1"
FIG1_AP = {
    "CX3.-(2)-CX2.": 3, "CX3.-(1)-CX2.": 2, "OX1.-(3)-CX2.": 2, "NX2-(1)-CX2.": 2,
    "CX3.-(3)-CX2.": 1, "CX2.-(2)-CX2.": 1, "CX2.-(1)-CX2.": 1, "CX2.-(3)-CX2.": 1,
    "CX3.-(1)-CX3.": 1, "NX2-(3)-CX3.": 1, "NX2-(2)-CX3.": 1, "OX1.-(2)-CX3.": 1,
    "OX1.-(4)-NX2": 1, "NX2-(2)-CX2.": 1, "OX1.-(1)-CX3.": 1, "OX1.-(2)-CX2.": 1,
    "CX3.-(1)-CX1": 1, "CX2.-(4)-CX1": 1, "CX3.-(2)-CX1": 1, "OX1.-(3)-CX1": 1,
    "CX2.-(3)-CX1": 1, "CX2.-(2)-CX1": 1, "NX2-(3)-CX1": 1,
}
FIG1_BP = {
    "4-(3)-6": 3, "6-(1)-6": 3, "6-(2)-6": 3, "6-(3)-6": 3, "6-(2)-7": 3,
    "3-(1)-6": 2, "3-(2)-6": 2, "4-(2)-6": 2, "6-(1)-7": 2, "3-(4)-4": 1,
    "3-(3)-6": 1, "3-(3)-7": 1, "4-(1)-7": 1, "6-(4)-6": 1,
}
FIG1_TT = {
    "OX1.-CX3.-CX3.-CX2.": 1, "OX1.-CX3.-CX3.-CX1": 1, "CX3.-CX3.-CX2.-CX2.": 1,
    "CX2.-CX3.-CX3.-CX2.": 1, "CX2.-CX3.-CX3.-CX1": 1, "NX2-CX2.-CX3.-CX3.": 1,
    "OX1.-CX3.-CX2.-CX2.": 1, "CX3.-CX2.-NX2-CX2.": 1, "NX2-CX2.-CX2.-CX3.": 1,
    "NX2-CX2.-CX3.-CX1": 1, "CX2.-NX2-CX2.-CX2.": 1,
}
FIG1_BT = {"4-7-6-6": 3, "6-6-7-6": 3, "3-6-6-7": 2, "6-3-6-6": 2, "3-6-6-6": 1}

_PAPER_ATOM = re.compile(r"([A-Z][a-z]?)X(\d)(\.?)$")


def _paper_atom(tok):
    """Paper atom type -> ours: 'CX3.' -> 'C3.1', 'NX2' -> 'N2.0', '6' -> '6'."""
    g = _PAPER_ATOM.match(tok)
    return f"{g.group(1)}{g.group(2)}.{1 if g.group(3) else 0}" if g else tok


def _paper_keys(table, pairs):
    """Re-key a Fig. 1 table in this package's canonical key format."""
    out = Counter()
    for key, n in table.items():
        if pairs:
            a, d, b = re.fullmatch(r"(.+)-\((\d+)\)-(.+)", key).groups()
            lo, hi = sorted((_paper_atom(a), _paper_atom(b)))
            out[f"{lo}-{d}-{hi}"] += n
        else:
            seq = tuple(_paper_atom(t) for t in key.split("-"))
            out["-".join(min(seq, seq[::-1]))] += n
    return dict(out)


@pytest.mark.parametrize("family,table,pairs", [
    ("AP", FIG1_AP, True), ("BP", FIG1_BP, True),
    ("TT", FIG1_TT, False), ("BT", FIG1_BT, False),
], ids=["ap", "bp", "tt", "bt"])
def test_kearsley_fig1_worked_example(family, table, pairs):
    """The whole pipeline reproduces every descriptor and count the paper
    lists for its sample molecule -- the strongest fidelity check available,
    since it fixes the atom typing, the distance convention and the
    enumeration at once."""
    df = SheridanDescriptors(descriptors=("ap", "bp", "tt", "bt")).transform([FIG1_SMILES])
    assert _row_counts(df, 0, family) == {f"{family}_{k}": n
                                          for k, n in _paper_keys(table, pairs).items()}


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
    """A flat carbon with three heavy neighbours, at least one of them N or O,
    is "buried" -> type 7 (Kearsley's script: 'C&x3&sp2~neg > 7 *  {a flat
    carbon atom surrounded by ge 1 neg atoms}'). One N/O is enough -- Fig. 1
    types the pyridone C=O carbon 7 -- but the carbon must be sp2 and have
    three heavy neighbours."""
    def carbon_labels(smi):
        m = Chem.MolFromSmiles(smi)
        lbl = _bp_labels(m)
        return [lbl[a.GetIdx()] for a in m.GetAtoms() if a.GetAtomicNum() == 6]

    for smi in ("OC(=O)c1ccccc1", "NC(=N)N", "CC(=O)NC",  # carboxyl, guanidine, amide
                "CC(=O)C", "Oc1ccccc1", "CC#N"):          # ketone, phenol C-O, nitrile (sp)
        assert "7" in carbon_labels(smi), smi
    assert "7" not in carbon_labels("COC(C)OC")    # acetal C: two O, but sp3 -> 6
    assert "7" not in carbon_labels("CC=O")        # aldehyde C: only two heavy neighbours
    assert "7" not in carbon_labels("c1ccncc1")    # pyridine CH next to N: two heavy neighbours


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


# ---- PATTY bp typing vs the published, hand-labelled structures ----------
# Expected values are heteroatom (non-carbon) bp-class histograms read off the
# figures. Carbons are left out: the figures label them only partly (compare
# the complete, machine-generated Fig. 1 above, which does pin the carbons).
def _bp_hetero_hist(smi):
    m = Chem.MolFromSmiles(smi)
    lbl = _bp_labels(m)
    return dict(Counter(lbl[a.GetIdx()] for a in m.GetAtoms()
                        if a.GetAtomicNum() != 6))


# Bush & Sheridan 1993, Fig. 3: all 20 structures, typed with the 1993 version
# of the script. SMILES follow the figure's drawing where it matters (muscimol
# as the keto form, vinbarbital as the iminol tautomer, minoxidil as N-oxide).
BUSH_FIG3 = [
    ("arginine",         "NC(=N)NCCCC(N)C(=O)O",                          {"1": 4, "2": 2}),
    ("carbarsone",       "NC(=O)Nc1ccc(cc1)[As](=O)(O)O",                 {"2": 3, "3": 2, "4": 1, "7": 1}),
    ("chloramphenicol",  "OCC(NC(=O)C(Cl)Cl)C(O)c1ccc(cc1)[N+](=O)[O-]",  {"3": 1, "4": 3, "5": 2, "6": 2, "7": 1}),
    ("citrinin",         "CC1OC=C2C(O)=C(C(O)=O)C(=O)C(C)=C2C1C",         {"2": 2, "4": 1, "5": 2}),
    ("cyclophosphamide", "ClCCN(CCCl)P1(=O)NCCCO1",                       {"3": 1, "4": 2, "6": 2, "7": 2}),
    ("cytidine",         "Nc1ccn(C2OC(CO)C(O)C2O)c(=O)n1",                {"3": 1, "4": 3, "5": 3, "7": 1}),
    ("diazepam",         "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",           {"4": 2, "6": 1, "7": 1}),
    ("diazinon",         "CCOP(=S)(OCC)Oc1cc(C)nc(C(C)C)n1",              {"4": 5, "6": 1, "7": 1}),
    ("isometamidium",    "CC[n+]1c(-c2ccccc2)c2cc(NN=Nc3cccc(C(N)=N)c3)ccc2c2ccc(N)cc21",
     {"1": 3, "3": 2, "4": 2}),
    ("methazolamide",    "CC(=O)N=C1SC(=NN1C)S(N)(=O)=O",                 {"4": 5, "5": 1, "6": 1, "7": 2}),
    ("methotrexate",     "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(cc1)C(=O)NC(CCC(=O)O)C(=O)O",
     {"2": 4, "3": 3, "4": 3, "5": 2, "7": 1}),
    ("minoxidil",        "Nc1cc(N2CCCCC2)nc(N)[n+]1[O-]",                 {"3": 2, "4": 2, "7": 2}),
    ("muscimol",         "NCC1=CC(=O)NO1",                                {"1": 1, "2": 2, "4": 1}),
    ("oxfendazole",      "COC(=O)Nc1nc2ccc(cc2[nH]1)S(=O)c1ccccc1",       {"3": 1, "4": 3, "5": 2, "7": 1}),
    ("pyridoxal-5-P",    "Cc1ncc(COP(O)(O)=O)c(C=O)c1O",                  {"2": 3, "4": 2, "5": 2, "7": 1}),
    ("trimethaphan",     "O=C1N(Cc2ccccc2)C2C[S+]3CCCC3C2N1Cc1ccccc1",    {"1": 1, "4": 1, "7": 2}),
    ("vinbarbital",      "CCC=C(C)C1(CC)C(O)=NC(=O)NC1=O",                {"3": 1, "4": 2, "5": 2}),
    ("xylazine",         "Cc1cccc(C)c1NC1=NCCCS1",                        {"1": 2, "6": 1}),
]

# The two Fig. 3 structures where Kearsley's 1996 script, implemented here,
# departs from the 1993 one that labelled the figure. Each rule below is in
# Bush Fig. 2 and absent from Kearsley's supplementary script.
#   (name, SMILES, Fig. 3 labels, this package, 1993-only rule)
BUSH_FIG3_SUPERSEDED = [
    ("sulfisoxazole", "Cc1c(C)c(NS(=O)(=O)c2ccc(N)cc2)on1",
     {"2": 3, "3": 1, "4": 2, "7": 1}, {"3": 1, "4": 4, "5": 1, "7": 1},
     "ar-S(~O)(~O)-N&x2-sp2 > * 7 2 2 2 * (acidic aryl sulfonamide as anion)"),
    ("tenuazonic-acid", "CCC(C)C1NC(=O)C(C(C)=O)=C1O",
     {"2": 2, "3": 1, "4": 1}, {"3": 1, "5": 3},
     "special ionizations of adjacent keto/enols (> 2 7 6 7 4 ...)"),
]

# Kearsley 1996, Fig. 2: the ten probe molecules, typed with the script
# implemented here.
KEARSLEY_FIG2 = [
    ("morphine",     "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5",              {"1": 1, "4": 1, "5": 2}),
    ("cycliramine",  "CN1CCC(=C(c2ccc(Cl)cc2)c2ccccn2)CC1",               {"1": 1, "4": 1, "6": 1}),
    ("diazepam",     "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",               {"4": 2, "6": 1, "7": 1}),
    ("apomorphine",  "CN1CCc2cccc3c2C1Cc1ccc(O)c(O)c1-3",                 {"1": 1, "5": 2}),
    ("captopril",    "CC(CS)C(=O)N1CCCC1C(=O)O",                          {"2": 2, "4": 1, "6": 1, "7": 1}),
    ("fenoterol",    "CC(Cc1ccc(O)cc1)NCC(O)c1cc(O)cc(O)c1",              {"1": 1, "5": 4}),
    ("diethylstilbestrol", "CCC(=C(CC)c1ccc(O)cc1)c1ccc(O)cc1",           {"5": 2}),
    ("RS-86",        "CCN1C(=O)CC2(CCN(C)CC2)C1=O",                       {"1": 1, "4": 2, "7": 1}),
    ("serotonin",    "NCCc1c[nH]c2ccc(O)cc12",                            {"1": 1, "3": 1, "5": 1}),
    ("gaboxadol",    "Oc1noc2CNCCc12",                                    {"1": 1, "2": 2, "4": 1}),
]


@pytest.mark.parametrize("name,smi,expected", BUSH_FIG3, ids=[c[0] for c in BUSH_FIG3])
def test_patty_bush_fig3_heteroatom_typing(name, smi, expected):
    assert _bp_hetero_hist(smi) == expected


@pytest.mark.parametrize("name,smi,fig3,expected,rule", BUSH_FIG3_SUPERSEDED,
                         ids=[c[0] for c in BUSH_FIG3_SUPERSEDED])
def test_patty_fig3_structures_typed_by_the_1996_script(name, smi, fig3, expected, rule):
    """Where the 1993 and 1996 scripts disagree, the 1996 one wins: it is the
    script the Kearsley descriptors were built with."""
    assert _bp_hetero_hist(smi) == expected
    assert expected != fig3, rule


def test_fig3_coverage_ledger():
    """Every one of the 20 Fig-3 structures is accounted for, once."""
    names = [c[0] for c in BUSH_FIG3] + [c[0] for c in BUSH_FIG3_SUPERSEDED]
    assert len(names) == len(set(names)) == 20


@pytest.mark.parametrize("name,smi,expected", KEARSLEY_FIG2, ids=[c[0] for c in KEARSLEY_FIG2])
def test_patty_kearsley_fig2_heteroatom_typing(name, smi, expected):
    assert _bp_hetero_hist(smi) == expected


def test_bp_hydroxyl_is_polar():
    """A hydroxyl oxygen is simultaneously donor and acceptor -> polar (5)
    (PATTY: 'Type 5 polar ... e.g. hydroxyl oxygen')."""
    for smi in ("CCO", "OCc1ccccc1", "Oc1ccccc1"):  # alcohol, benzyl alcohol, phenol
        m = Chem.MolFromSmiles(smi)
        o = next(a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 8)
        assert _bp_labels(m)[o] == "5", smi


def test_bp_sulfonamide_typing():
    """Kearsley's script: the sulfonyl S is 'other' (7), its O's acceptors (4),
    and the N polar (5) when it is -NH2 or an N-H on an sp2/sp atom
    ('*-S,P&x4(~O,S&x1)(~O,S&x1)~N&x1 > * 77 84 84 85' and the N&x2-sp2,sp
    form). Otherwise the N follows the conjugated-N rules: donor (3) with an
    H, 'other' (7) when fully substituted."""
    def sulfonamide_n(smi):
        m = Chem.MolFromSmiles(smi)
        n = next(a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 7
                 and any(nb.GetAtomicNum() == 16 for nb in a.GetNeighbors()))
        return _bp_labels(m)[n]

    assert _bp_hetero_hist("CS(N)(=O)=O") == {"7": 1, "4": 2, "5": 1}
    assert sulfonamide_n("Nc1ccc(S(=O)(=O)N)cc1") == "5"       # primary
    assert sulfonamide_n("CC(=O)NS(=O)(=O)c1ccccc1") == "5"    # N-H on sp2
    assert sulfonamide_n("CNS(=O)(=O)c1ccccc1") == "3"         # N-H on sp3
    assert sulfonamide_n("CN(C)S(=O)(=O)c1ccccc1") == "7"      # no N-H


def test_bp_oxyanions_type_every_terminal_oxygen():
    """Sulfonate, sulfate and phosphate anions are resonance-symmetric: every
    terminal O is an anion, not just the one drawn with the H or the charge
    ('S,Se&x4(~O,S&x1)(~O,S&x1)~O,S&x1 > 77 42 42 42',
    'P,As&x3,x4(~O,S&x1)~O,S&x1 > 77 32 32'). A phosphodiester has two
    terminal O's and is an anion too; a phosphotriester has one and is not."""
    assert _bp_hetero_hist("CS(=O)(=O)O") == {"7": 1, "2": 3}
    assert _bp_hetero_hist("COP(=O)(O)O") == {"7": 1, "2": 3, "4": 1}
    assert _bp_hetero_hist("COP(=O)(O)OC") == {"7": 1, "2": 2, "4": 2}
    assert _bp_hetero_hist("COP(=O)(OC)OC") == {"7": 1, "4": 4}


def test_bp_nitrogen_classes():
    """The N rules of the script: a non-conjugated sp3 N is a basic amine (1);
    an N-H next to an sp2 atom is a donor (3); a fully substituted conjugated
    N has neither proton nor available lone pair -> other (7); -N= is an
    acceptor (4); the two N's of an N-H imidazole are equivalent by
    tautomerism -> polar (5)."""
    def n_labels(smi):
        m = Chem.MolFromSmiles(smi)
        lbl = _bp_labels(m)
        return [lbl[a.GetIdx()] for a in m.GetAtoms() if a.GetAtomicNum() == 7]

    assert n_labels("CCN(CC)CC") == ["1"]              # tertiary amine
    assert n_labels("Nc1ccccc1") == ["3"]              # aniline
    assert n_labels("CC(=O)NC") == ["3"]               # secondary amide
    assert n_labels("CC(=O)N(C)C") == ["7"]            # tertiary amide
    assert n_labels("CN(C)c1ccccc1") == ["7"]          # N,N-dialkylaniline
    assert n_labels("c1ccc2[nH]ccc2c1") == ["3"]       # indole N-H
    assert n_labels("Cn1cccc1") == ["7"]               # N-methylpyrrole
    assert n_labels("c1ccncc1") == ["4"]               # pyridine
    assert n_labels("c1c[nH]cn1") == ["5", "5"]        # imidazole
    assert n_labels("Cn1ccnc1") == ["7", "4"]          # N-methylimidazole
    assert n_labels("C[n+]1ccccc1") == ["1"]           # N-alkylpyridinium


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


# PATTY sees only heavy atoms and bond orders, and Kearsley ignore the drawn
# formal charges ("may be unreliable for this purpose and are ignored"), so the
# class must not depend on whether a SMILES draws a group neutral or ionised.
BP_DRAWN_IONISED = [
    ("amine",            "CCN",                      "CC[NH3+]",                    {"1": 1}),
    ("carboxyl",         "CC(=O)O",                  "CC(=O)[O-]",                  {"2": 2}),
    ("amidine",          "CC(=N)N",                  "CC(=[NH2+])N",                {"1": 2}),
    ("guanidine",        "CNC(=N)N",                 "CNC(=[NH2+])N",               {"1": 3}),
    ("tetrazole",        "Cc1nnn[nH]1",              "Cc1nnn[n-]1",                 {"2": 4}),
    ("sulfonic acid",    "CS(=O)(=O)O",              "CS(=O)(=O)[O-]",              {"2": 3, "7": 1}),
    ("phenol",           "Oc1ccccc1",                "[O-]c1ccccc1",                {"5": 1}),
    ("pyridine",         "c1ccncc1",                 "c1cc[nH+]cc1",                {"4": 1}),
    ("acyl-sulfonamide", "CC(=O)NS(=O)(=O)c1ccccc1", "CC(=O)[N-]S(=O)(=O)c1ccccc1",
     {"4": 3, "5": 1, "7": 1}),
]


@pytest.mark.parametrize("name,neutral,ionised,expected", BP_DRAWN_IONISED,
                         ids=[c[0] for c in BP_DRAWN_IONISED])
def test_bp_typing_independent_of_drawn_protonation(name, neutral, ionised, expected):
    """A group gets the same class however its protonation is drawn
    (regression: =[NH2+] amidinium/guanidinium and [N-] sulfonamide fell
    through to the default donor class)."""
    assert _bp_hetero_hist(neutral) == expected
    assert _bp_hetero_hist(ionised) == expected


# ---- ap / tt vs RDKit's native atom-pair / topological-torsion fingerprints --
# An independent implementation of the same Carhart/Nilakantan descriptors.
# The two agree feature for feature except where Kearsley's conventions differ
# from RDKit's, each pinned by its own test below: lone-pair-donating aromatic
# atoms and the groups whose representation Kearsley fix (pi count), and
# 3-membered rings (tt). The probes here avoid those: alcohol, alkane, pyridine,
# an ester, quinoline, an amide, morphine, protonated unsaturated atoms
# (=[NH2+], =[OH+]) that carry explicit H, and a chain longer than RDKit's
# distance cap so the cap is exercised on both sides.
RDKIT_CMP = [
    "CCO", "CCCC", "c1ccncc1",
    "CC(C)Cc1ccc(C(C)C(=O)OC)cc1", "c1ccc2ncccc2c1", "CC(=O)NC",
    "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5",  # morphine
    "CC=[NH2+]", "CC(=[OH+])C",  # explicit-H pi atoms
    "C" * 40,  # span > 30: RDKit's distance cap must agree with max_len=30
]


def test_carhart_typing_is_rdkit_atom_code():
    """Our Carhart label partitions atoms identically to RDKit's atom-pair atom
    code: a bijection between our labels and RDKit's integer codes."""
    fwd, rev = {}, {}
    for smi in RDKIT_CMP:
        m = Chem.MolFromSmiles(smi)
        for a, ml in zip(m.GetAtoms(), _carhart_labels(m)):
            rc = rdMolDescriptors.GetAtomPairAtomCode(a)
            assert fwd.setdefault(ml, rc) == rc, f"{ml} -> two codes"
            assert rev.setdefault(rc, ml) == ml, f"code {rc} -> two labels"


def test_lone_pair_aromatic_atoms_have_no_pi_electron():
    """Pi electrons are bond-order excess on the Kekule structure (Carhart:
    'the sum of the bond orders minus the number of neighbors'), so an aromatic
    atom that only donates a lone pair -- pyrrole N, furan O, thiophene S --
    has none, as Kearsley Fig. 1 shows for the pyridone N-H ('NX2', 'an sp3
    nitrogen'). RDKit's atom-pair code gives every aromatic atom one; that is
    the one place the two typings differ."""
    def hetero(smi):
        m = Chem.MolFromSmiles(smi)
        return [(lbl, Utils.ExplainAtomCode(rdMolDescriptors.GetAtomPairAtomCode(a))[2])  # RDKit's pi count
                for a, lbl in zip(m.GetAtoms(), _carhart_labels(m)) if a.GetAtomicNum() != 6]

    assert hetero("c1cc[nH]c1") == [("N2.0", 1)]                 # pyrrole
    assert hetero("c1ccoc1") == [("O2.0", 1)]                    # furan
    assert hetero("c1ccsc1") == [("S2.0", 1)]                    # thiophene
    assert hetero("Cn1ccnc1") == [("N3.0", 1), ("N2.1", 1)]      # N-methylimidazole
    assert hetero("c1ccncc1") == [("N2.1", 1)]                   # pyridine: both agree


def test_prepared_representation_fixes_pi_counts():
    """Kearsley fix the drawn representation before typing: "both oxygens in a
    carboxylate should be sp2 even though the bonds are drawn differently", and
    dative groups must not depend on how they are drawn. The pi counts come
    from the PATTY intermediate types (carboxylate O '32' = one pi electron;
    nitro '77 84 84'; sulfonyl '77 84'; amidine '11 11'; tetrazole '52')."""
    def labels(smi, z):
        m = Chem.MolFromSmiles(smi)
        return [l for a, l in zip(m.GetAtoms(), _carhart_labels(m)) if a.GetAtomicNum() == z]

    assert labels("CC(=O)O", 8) == ["O1.1", "O1.1"]              # acid: both O sp2
    assert labels("CC(=O)[O-]", 8) == ["O1.1", "O1.1"]           # same, drawn ionised
    assert labels("C[N+](=O)[O-]", 8) == ["O1.1", "O1.1"]        # nitro O's equivalent
    assert labels("C[N+](=O)[O-]", 7) == ["N3.0"]
    assert labels("CS(C)(=O)=O", 16) == ["S4.0"]                 # sulfonyl S: pi 0
    assert labels("CS(C)(=O)=O", 8) == ["O1.1", "O1.1"]
    assert labels("CC(=N)N", 7) == ["N1.0", "N1.0"]              # amidinium N's equivalent
    assert labels("Cc1nnn[nH]1", 7) == ["N2.1"] * 4              # tetrazole N's equivalent
    assert labels("CC(=O)C", 8) == ["O1.1"]                      # plain carbonyl: as drawn
    assert labels("CCO", 8) == ["O1.0"]


def test_uncommon_elements_share_one_atom_type():
    """Carhart: only C, O, N, S, F, Cl, Br, I, P, Si, B, Se and As are typed
    explicitly; 'the generic symbol "Y" is used for atoms of any other type'."""
    for smi, expected in [("C[Hg]C", "Y2.0"), ("C[Sn](C)(C)C", "Y4.0"), ("C[Se]C", "Se2.0")]:
        m = Chem.MolFromSmiles(smi)
        assert _carhart_labels(m)[1] == expected, smi


# Full-multiset comparison: parse our real _pairs/_torsions string keys back to
# (element, #nbrs, #pi) tuples and compare to RDKit's fingerprints decoded via
# ExplainPairScore/ExplainPathScore. Canonical end/direction order is applied to
# BOTH sides (RDKit orders ends by integer code, we by label string).
_LABEL_RE = re.compile(r"([A-Z][a-z]?)(\d+)\.(\d+)$")


def _parse_label(s):
    g = _LABEL_RE.match(s)
    return (g.group(1), int(g.group(2)), int(g.group(3)))


def _mine_ap_multiset(m):
    lbl = _carhart_labels(m)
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
    lbl = _carhart_labels(m)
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
    not three."""
    m = Chem.MolFromSmiles("CC=[NH2+]")  # protonated imine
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


@pytest.mark.parametrize("smi,n_three_rings", [
    ("C1CC1", 1), ("C1OC1", 1), ("C1CC12CC2", 2),
    ("NC1CC1c1ccccc1", 1),  # tranylcypromine
])
def test_tt_differs_from_rdkit_only_by_closed_three_ring_paths(smi, n_three_rings):
    """RDKit emits a closed i-j-k-i "torsion" per 3-membered ring; a torsion
    here is four *distinct* atoms, as Nilakantan specify ('Checks are made to
    assure that the atoms in the TT quartet are distinct'). Pinned so the
    difference cannot silently grow: ours must be a sub-multiset of RDKit's,
    short by exactly one feature per 3-ring; ap is unaffected."""
    m = Chem.MolFromSmiles(smi)
    mine, ref = _mine_tt_multiset(m), _rdkit_tt_multiset(m)
    assert not (mine - ref)
    assert sum((ref - mine).values()) == n_three_rings
    assert _mine_ap_multiset(m) == _rdkit_ap_multiset(m)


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
    # "Each atom can be in two buckets": a value exactly on a boundary touches
    # three ranges and must still get two *adjacent* ones -- the bucket centred
    # on it and the next one out. 0.0 is what every atom without a logP
    # coefficient (P, B, ...) gets, so this is not a measure-zero case.
    assert _value_buckets(0.0) == (4, 5)
    assert _value_buckets(-0.50) == (1, 2)   # paper: 1 = "-0.50 or below"
    assert _value_buckets(0.50) == (6, 7)    # paper: 7 = "0.50 or above"
    assert _value_buckets(-0.25) == (2, 3)
    assert _value_buckets(0.25) == (5, 6)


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


def test_empty_input_gives_empty_frame():
    """No SMILES in -> an empty frame with the SMILES column, not a crash, so
    callers can featurise a possibly-empty batch without special-casing."""
    df = SheridanDescriptors().transform([])
    assert df.shape == (0, 1)
    assert df.columns == ["SMILES"]


def test_unparseable_smiles_keeps_row_and_warns():
    """Row order/length must match the input even when a SMILES is invalid: the
    bad row is kept (original string, all-zero counts) and reported."""
    with pytest.warns(UserWarning, match="1 SMILES failed to parse"):
        df = SheridanDescriptors(descriptors=("ap",)).transform(["CCO", "not_a_smiles", "CCN"])
    assert df["SMILES"].to_list() == ["CCO", "not_a_smiles", "CCN"]
    assert all(df[c][1] == 0 for c in df.columns if c != "SMILES")


# ---- cp / ct charges: Gasteiger-Marsili on Kearsley's prepared molecule ----
def _gm(z, hyb=0):
    abc = _GM_PARAMS[(z, hyb)]
    return (*abc, _GM_H_CATION if z == 1 else sum(abc))


def test_peoe_reproduces_gasteiger_table_2():
    """Gasteiger & Marsili 1980, Table 2: methyl fluoride after the sixth
    iteration has qC = 79, qF = -253, qH = 58 (10^-3 e). Fixes the parameters,
    the chi+ scaling (20.02 eV for H), the 1/2^n damping and the iteration
    count."""
    q = _peoe([_gm(6), _gm(9), _gm(1), _gm(1), _gm(1)],
              [(0, 1), (0, 2), (0, 3), (0, 4)], [0.0] * 5)
    assert [round(1000 * x) for x in q] == [79, -253, 58, 58, 58]


def _prepared_charges(smi):
    m = Chem.MolFromSmiles(smi)
    pis, formal = _prepared_atoms(m, _patty_types(m))
    molh, charges, _missing = _kearsley_charges(m, pis, formal)
    return m, molh, formal, charges


def test_charges_start_from_ph7_formal_charges():
    """The charge calculation starts from the ionisation state at physiological
    pH, not the drawn one: -1/2 on each carboxylate oxygen (intermediate type
    '32'), +1 on a basic amine, +1/3 on each guanidinium N. PEOE only moves
    charge along bonds, so the molecule keeps that total."""
    for smi in ("CC(=O)O", "CC(=O)[O-]"):                       # drawn either way
        m, _molh, formal, charges = _prepared_charges(smi)
        o = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 8]
        assert [formal[i] for i in o] == [-0.5, -0.5]
        assert charges[o[0]] == pytest.approx(charges[o[1]])    # the two O's are equivalent
        assert sum(charges) == pytest.approx(-1.0)
    _m, _molh, formal, charges = _prepared_charges("NC(=N)NCCCC(N)C(=O)O")  # arginine
    assert sorted(f for f in formal if f) == pytest.approx([-0.5, -0.5, 1 / 3, 1 / 3, 1 / 3, 1.0])
    assert sum(charges) == pytest.approx(1.0)


def test_hydrogens_are_added_to_heteroatoms_only():
    """'Explicit hydrogens are added to heteroatoms based on element,
    hybridization, and formal charge. For instance, a tertiary amine with a
    formal charge of +1 would receive one hydrogen.' Carbons get none, and an
    ionised acid has none left."""
    def polar_h(smi):
        m, molh, _formal, _charges = _prepared_charges(smi)
        return [molh.GetAtomWithIdx(i).GetNeighbors()[0].GetSymbol()
                for i in range(m.GetNumAtoms(), molh.GetNumAtoms())]

    assert polar_h("CN(C)C") == ["N"]                # the paper's example
    assert polar_h("CCN") == ["N", "N", "N"]         # primary amine -> NH3+
    assert polar_h("C[N+](C)(C)C") == []             # quaternary
    assert polar_h("CCO") == ["O"]
    assert polar_h("CC(=O)O") == []                  # carboxylate
    assert polar_h("CC(=N)N") == ["N"] * 4           # amidinium: two H on each N
    assert polar_h("CCCC") == []                     # no hydrogens on carbon
    assert polar_h("c1cc[nH]c1") == ["N"]
    assert polar_h("c1ccncc1") == []


def test_features_do_not_depend_on_drawn_ionisation():
    """Kearsley: 'The formal charges already in MACCS may be unreliable for
    this purpose and are ignored.' Every family must give the same features
    for a group drawn neutral or ionised."""
    feat = SheridanDescriptors()
    for neutral, ionised in [("CC(=O)O", "CC(=O)[O-]"), ("CCN", "CC[NH3+]"),
                             ("CC(=N)N", "CC(=[NH2+])N"), ("Cc1nnn[nH]1", "Cc1nnn[n-]1"),
                             ("CCc1ccncc1", "CCc1cc[nH+]cc1")]:
        a, b = feat.transform([neutral]), feat.transform([ionised])
        assert set(a.columns) == set(b.columns), (neutral, ionised)
        for c in (col for col in a.columns if col != "SMILES"):
            assert a[c][0] == b[c][0], f"{neutral} vs {ionised}: {c} differs"


def test_families_are_independent_of_each_other():
    """A family's features must not depend on which other families are
    computed in the same call (regression: cp built its hydrogen-augmented
    molecule from a copy that still carried the heavy-atom distance matrix
    cached by ap/bp, and read pair distances from stale memory)."""
    smis = ["NCCc1ccc(O)cc1", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "CC(=O)Nc1ccccc1"]
    together = SheridanDescriptors().transform(smis)
    for fam in ("ap", "bp", "hp", "cp", "tt", "bt", "ht", "ct"):
        alone = SheridanDescriptors(descriptors=(fam,)).transform(smis)
        for i in range(len(smis)):
            assert _row_counts(alone, i, fam.upper()) == _row_counts(together, i, fam.upper()), fam


def test_cp_warns_when_an_element_has_no_gasteiger_parameters():
    """Gasteiger's Table 1 covers H, C, N, O, S and the halogens. Any other
    element cannot take part in the charge equalisation; that must be
    reported, not silent."""
    feat = SheridanDescriptors(descriptors=("cp",))
    with pytest.warns(UserWarning, match="No Gasteiger-Marsili parameters for Se"):
        feat.transform(["C[Se]C"])


def test_atom_pairs_are_not_capped_by_default():
    """'A molecule with n atoms will have n(n-1)/2 atom pairs': every pair
    counts unless a cap is asked for (RDKit's fingerprint stops at 30 bonds).
    Atoms of different fragments are not a pair at any distance."""
    chain = "C" * 40
    ap = lambda **kw: SheridanDescriptors(descriptors=("ap",), **kw)
    df = ap().transform([chain])
    assert sum(df[c][0] for c in df.columns if c.startswith("AP_")) == comb(40, 2)
    capped = ap(max_path_len=30).transform([chain])
    assert sum(capped[c][0] for c in capped.columns if c.startswith("AP_")) < comb(40, 2)
    two = ap(strip_salts=False).transform(["CCO.CCN"])
    assert sum(two[c][0] for c in two.columns if c.startswith("AP_")) == 2 * comb(3, 2)
