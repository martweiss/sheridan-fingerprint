"""Kearsley physicochemical topological descriptors.

Count-based atom-pair and topological-torsion fingerprints under four
atom-typing schemes, after:

    Kearsley, S. K.; Sallamack, S.; Fluder, E. M.; Andose, J. D.; Mosley, R. T.;
    Sheridan, R. P. Chemical Similarity Using Physiochemical Property
    Descriptors. J. Chem. Inf. Comput. Sci. 1996, 36, 118-127.

Eight families are produced (pair / torsion x atom typing):

    ap, tt   element / heavy-neighbour / pi-electron typing (Carhart 1985,
             Nilakantan 1987)
    bp, bt   PATTY binding-property class (Bush & Sheridan, JCICS 1993, 33, 756)
    hp, ht   Klopman-Wang atomic logP, bucketed (Klopman & Wang, JCC 1991, 12, 1025)
    cp, ct   Gasteiger-Marsili partial charge, bucketed (Tetrahedron 1980, 36, 3219)

``SheridanDescriptors().transform(smiles)`` returns a wide polars frame of
integer counts (one column per feature key). The Klopman-Wang logP model is
implemented inline; ``kw_logp``, ``kw_atom_logp`` and ``kw_fragment_counts`` are
public. The only dependencies are rdkit and polars.

Notes
-----
- ap/tt reproduce RDKit's atom-pair / topological-torsion count fingerprints.
- bp/bt implement the PATTY Fig. 2 ruleset. Several edge cases are not covered:
  dative nitro / N-oxide forms, azide, sulfoxide variants, imidazole tautomers,
  and single-heteroatom aromatic-carbon typing.
- hp/ht use the eq. 2 coefficients with a subset of the Table I star fragments;
  environments outside that subset contribute their element term only.
- cp/ct use RDKit Gasteiger charges on the molecule as supplied, not Kearsley's
  pH-7 fractional-charge preparation.
- Hydrogens (including explicit ``[H]``/``[2H]``) are removed before typing.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from itertools import combinations

import polars as pl
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

_PREFIX = {
    "ap": "AP", "bp": "BP", "hp": "HP", "cp": "CP",
    "tt": "TT", "bt": "BT", "ht": "HT", "ct": "CT",
}
_PAIRS = {"ap", "bp", "hp", "cp"}
_TORSIONS = {"tt", "bt", "ht", "ct"}


# --- Carhart atom typing (ap/tt) ------------------------------------------
def _num_pi_electrons(atom: Chem.Atom) -> int:
    """Number of pi electrons on an atom (RDKit atom-pair convention)."""
    if atom.GetIsAromatic():
        return 1
    if atom.GetHybridization() != Chem.HybridizationType.SP3:
        try:
            ev = atom.GetValence(Chem.ValenceType.EXPLICIT)
        except (AttributeError, TypeError):  # RDKit < 2025
            ev = atom.GetExplicitValence()
        # subtract explicit (bracket) H: they count toward explicit valence but
        # not degree, so for protonated unsaturated atoms (e.g. =[NH2+]) omitting
        # them inflates the pi count and diverges from RDKit's atom-pair code.
        return max(0, ev - atom.GetNumExplicitHs() - atom.GetDegree())
    return 0


def _carhart_label(atom: Chem.Atom) -> str:
    """Carhart atom type: element, heavy-neighbour count, pi-electron count."""
    return f"{atom.GetSymbol()}{atom.GetDegree()}.{_num_pi_electrons(atom)}"


# --- shared property buckets (cp/ct and hp/ht) ----------------------------
# Overlapping bucket scheme for partial charge and atomic logP; each value falls
# in a lower and an upper bucket.
#   1: <=-0.50   2: -0.75..-0.25   3: -0.50..0.00   4: -0.25..0.25
#   5: 0.00..0.50   6: 0.25..0.75   7: >=0.50
_PROPERTY_BUCKETS = [
    (1, -math.inf, -0.50), (2, -0.75, -0.25), (3, -0.50, 0.00),
    (4, -0.25, 0.25), (5, 0.00, 0.50), (6, 0.25, 0.75), (7, 0.50, math.inf),
]


def _value_buckets(v: float) -> tuple[int, int]:
    """Lower and upper bucket index for a charge or logP value."""
    hits = [idx for idx, lo, hi in _PROPERTY_BUCKETS if lo <= v <= hi]
    return min(hits), max(hits)


# --- Klopman-Wang atomic logP (hp/ht) -------------------------------------
# Klopman & Wang, J. Comput. Chem. 1991, 12, 1025-1032. Molecular logP (eq. 2):
#     logP = 0.259 + sum_i coeff_i * count_i
# count_i is the number of atoms of an element (class A), the number of atoms at
# the centre of a star fragment (class B), or 1 for a saturated-hydrocarbon or
# amino-acid molecule (class C). Coefficients are from eq. 2; the class-B SMARTS
# are transcribed from Table I.
KW_CONST = 0.259
# atomic number -> coefficient (eq. 2; H and P were not significant)
ELEMENT_COEFF = {
    6: 0.320,    # C
    7: -0.901,   # N
    8: -0.940,   # O
    9: 0.244,    # F
    16: 0.545,   # S
    17: 0.614,   # Cl
    35: 0.822,   # Br
    53: 1.087,   # I
}

# Class-B star fragments (subset of Table I), ordered by precedence: each atom is
# assigned its first matching fragment, so multi-heteroatom carbonyl forms
# precede the generic carbonyl/imine. Environments not listed contribute only
# their element term.
_KW_FRAGMENTS: list[tuple[int, float, str]] = [
    (53, 0.196, "[CX3](=[OX1])[#7]"),        # amide / urea C (=O, -N)
    (55, 0.931, "[CX3](=[OX1])[OX2,OX1-]"),  # acid / ester C (=O, -O)
    (57, -1.235, "[CX3](=[OX1])[#16]"),      # thioester C (=O, -S)
    (47, 0.889, "[CX3](=[NX2])[#7]"),        # amidine C (=N, -N)
    (14, 0.0426, "[CX3]=[OX1]"),             # carbonyl C (=O)
    (12, -0.150, "[CX3]=[NX2]"),             # imine C (=N)
    (13, 0.461, "[c]-[OX2]"),                # aromatic C-O (phenol / aryl ether)
    (15, -0.248, "[c]-[F]"),                 # aromatic C-F (aryl fluoride; Table I wavy bond = conjugated)
    # Table I draws 17 like 15 (conjugated C-S), but KW's published pipamazine
    # (logP 4.69) assigns no C-S fragment to its diaryl sulfide, so aromatic C-S
    # is out of scope here; kept aliphatic. [c]-[#16] would regress pipamazine.
    (17, -0.897, "[CX4]-[#16]"),             # aliphatic C-S
]
_KW_FRAG_COMPILED = [(fid, c, Chem.MolFromSmarts(s)) for fid, c, s in _KW_FRAGMENTS]

_KW_F87_SAT_HC = 1.468       # saturated aliphatic hydrocarbon correction
_KW_F88_AMINO_ACID = -2.180  # amino-acid correction
_KW_AMINO_ACID = Chem.MolFromSmarts(
    "[NX3,NX4+;!$(N=*)][CX4][CX3](=[OX1])[OX2H1,OX1-]")


def _kw_is_sat_hydrocarbon(mol) -> bool:
    """True for a fully saturated aliphatic hydrocarbon."""
    if any(a.GetAtomicNum() not in (1, 6) for a in mol.GetAtoms()):
        return False
    return all(b.GetBondType() == Chem.BondType.SINGLE for b in mol.GetBonds())


def _kw_fragment_assignment(mol) -> dict[int, tuple[int, float]]:
    """Map each centre-atom index to the (fragment id, coeff) of its first
    matching star fragment, in precedence order."""
    assigned: dict[int, tuple[int, float]] = {}
    for fid, coeff, patt in _KW_FRAG_COMPILED:
        if patt is None:
            continue
        for match in mol.GetSubstructMatches(patt):
            center = match[0]
            if center not in assigned:
                assigned[center] = (fid, coeff)
    return assigned


def kw_fragment_counts(mol) -> Counter:
    """Count of each Klopman-Wang star fragment present, keyed by fragment id."""
    out: Counter = Counter()
    for _center, (fid, _c) in _kw_fragment_assignment(mol).items():
        out[fid] += 1
    return out


def kw_logp(mol) -> float:
    """Klopman-Wang molecular logP (eq. 2)."""
    total = KW_CONST
    for atom in mol.GetAtoms():
        total += ELEMENT_COEFF.get(atom.GetAtomicNum(), 0.0)
    for _center, (_fid, coeff) in _kw_fragment_assignment(mol).items():
        total += coeff
    if _kw_is_sat_hydrocarbon(mol):
        total += _KW_F87_SAT_HC
    if _KW_AMINO_ACID is not None and mol.HasSubstructMatch(_KW_AMINO_ACID):
        total += _KW_F88_AMINO_ACID
    return total


def kw_atom_logp(mol) -> dict[int, float]:
    """Per-atom logP (heavy atoms only).

    Each atom receives its element coefficient plus, for every star fragment it
    belongs to as centre or first neighbour, ``coeff / (1 + heavy neighbours of
    the centre)``. The per-atom values sum to the molecular logP less the
    constant and compound corrections.
    """
    per_atom = {a.GetIdx(): ELEMENT_COEFF.get(a.GetAtomicNum(), 0.0)
                for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    for center, (_fid, coeff) in _kw_fragment_assignment(mol).items():
        catom = mol.GetAtomWithIdx(center)
        heavy_nbrs = [n.GetIdx() for n in catom.GetNeighbors() if n.GetAtomicNum() > 1]
        size = 1 + len(heavy_nbrs)
        share = coeff / size
        per_atom[center] += share
        for nbr in heavy_nbrs:
            if nbr in per_atom:
                per_atom[nbr] += share
    return per_atom


def _kw_buckets(mol) -> dict[int, tuple[int, int]]:
    """Per-atom logP buckets from Klopman-Wang."""
    return {i: _value_buckets(lp) for i, lp in kw_atom_logp(mol).items()}


def _crippen_buckets(mol) -> dict[int, tuple[int, int]]:
    """Per-atom logP buckets from RDKit Wildman-Crippen contributions
    (alternative logP source for hp/ht)."""
    contribs = rdMolDescriptors._CalcCrippenContribs(mol)
    return {i: _value_buckets(lp) for i, (lp, _mr) in enumerate(contribs)}


# --- PATTY binding-property typing (bp/bt) --------------------------------
# Bush & Sheridan, JCICS 1993, 33, 756 (Fig. 2). Classes:
#   1 cation  2 anion  3 donor  4 acceptor  5 polar  6 hydrophobe  7 other
# Rules are applied in order; later rules override earlier ones. Each rule is
# (SMARTS, {match index: class}).
_BP_RULES: list[tuple[str, dict[int, int]]] = [
    ("[OX2H1]", {0: 5}),                                       # hydroxyl -> polar
    ("[NX2]=[#6]", {0: 4}),                                    # imine -N= -> acceptor (amidine/guanidine override below)
    ("[NX3;!$(N=*);!$(N#*);!$([NX3]C=[O,N,S]);!$([NX3]a);!$([NX3][#7,#8,#16])]",
     {0: 1}),                                                  # basic aliphatic amine -> cation
    ("[NX4+]", {0: 1}),                                        # quaternary N -> cation
    ("[NX2]=[CX3][NX3]", {0: 1, 2: 1}),                        # amidine N -> cation
    ("[NX3][CX3](=[NX2])[NX3]", {0: 1, 2: 1, 3: 1}),           # guanidinium N -> cation
    ("[nX2]", {0: 4}),                                         # pyridine-type aromatic N -> acceptor
    ("[nX3;H1]", {0: 3}),                                      # pyrrole-type NH -> donor
    ("[NX1]#[CX2]", {0: 4}),                                   # nitrile N -> acceptor
    ("[OX1,OX2H1][CX3]=[OX1]", {0: 2, 2: 2}),                  # carboxyl O -> anion
    ("[#6]1~[#7]~[#7]~[#7]~[#7]1", {1: 2, 2: 2, 3: 2, 4: 2}),  # tetrazole N -> anion
    ("[SX4](=[OX1])(=[OX1])[OX1,OX2H1]", {3: 2}),              # sulfonate / sulfonic O -> anion
    ("[PX4](=[OX1])([OX1,OX2H1])[OX1,OX2H1]", {2: 2, 3: 2}),   # phosphate O -> anion
    ("[SX4](=[OX1])(=[OX1])[NX3]", {3: 5}),                    # sulfonamide N -> polar
    # acidic aryl sulfonamide: an aryl-SO2 with a secondary N-H on an sp2/sp
    # neighbour is deprotonated at pH 7, so both O's and the N are anions
    # (PATTY Fig.2: ar-S(=O)(=O)-N&x2-sp2 -> 7 2 2 2). Overrides the polar N above;
    # primary (-SO2NH2) and N-sp3 sulfonamides stay polar.
    ("[a][SX4](=[OX1])(=[OX1])[NX3;H1][a,$([CX3]=*),$([CX2]#*)]",
     {2: 2, 3: 2, 4: 2}),                                      # acidic aryl sulfonamide -> anion
    ("[SX4]", {0: 7}),                                         # sulfone / sulfonamide / sulfonate S -> other
    ("[SX3](=[OX1])", {0: 7}),                                 # sulfoxide S -> other
    ("[PX4]", {0: 7}),                                         # phosphate / phosphonate P -> other
    ("[$([NX3](=O)=O),$([N+](=O)[O-])]", {0: 7}),              # nitro N -> other
    ("[$([CX3,CX2,c](~[#7,#8])~[#7,#8])]", {0: 7}),            # flat C with >=2 N/O neighbours -> other
]
_BP_COMPILED = [(Chem.MolFromSmarts(s), a) for s, a in _BP_RULES]


def _bp_labels(mol: Chem.Mol) -> list[str | None]:
    """Per-atom PATTY binding-property class as a string label."""
    HYDROPHOBE = {6, 14, 16, 34, 15, 33, 9, 17, 35, 53}  # C Si S Se P As + halogens
    types: list[int] = []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z == 7:
            t = 3            # N default: donor
        elif z == 8:
            t = 4            # O default: acceptor
        elif z in HYDROPHOBE:
            t = 6
        else:
            t = 7
        types.append(t)
    for patt, assign in _BP_COMPILED:
        if patt is None:
            continue
        for match in mol.GetSubstructMatches(patt):
            for pos, ty in assign.items():
                if pos < len(match):
                    types[match[pos]] = ty
    return [str(t) for t in types]


# --- pair / torsion enumeration -------------------------------------------
def _pairs(mol, labels, allowed, max_len) -> Counter:
    dm = Chem.GetDistanceMatrix(mol)
    out: Counter = Counter()
    for a, b in combinations(sorted(allowed), 2):
        if labels[a] is None or labels[b] is None:
            continue
        d = int(dm[a][b])
        if d < 1 or d > max_len:
            continue
        lo, hi = sorted((labels[a], labels[b]))
        out[f"{lo}-{d}-{hi}"] += 1
    return out


def _torsion_paths(mol, allowed):
    """Yield each unique 4-atom bonded path (i, j, k, m) over allowed atoms."""
    allowed = set(allowed)
    seen = set()
    for bond in mol.GetBonds():
        j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if j not in allowed or k not in allowed:
            continue
        nj = [n.GetIdx() for n in mol.GetAtomWithIdx(j).GetNeighbors()
              if n.GetIdx() in allowed and n.GetIdx() != k]
        nk = [n.GetIdx() for n in mol.GetAtomWithIdx(k).GetNeighbors()
              if n.GetIdx() in allowed and n.GetIdx() != j]
        for i in nj:
            for m in nk:
                if i == m:
                    continue
                path = (i, j, k, m)
                key = path if path <= path[::-1] else path[::-1]
                if key not in seen:
                    seen.add(key)
                    yield path


def _torsions(mol, labels, allowed) -> Counter:
    out: Counter = Counter()
    for i, j, k, m in _torsion_paths(mol, allowed):
        seq = (labels[i], labels[j], labels[k], labels[m])
        if any(x is None for x in seq):
            continue
        canon = min(seq, seq[::-1])
        out["-".join(canon)] += 1
    return out


def _pairs_dual(mol, buckets, allowed, max_len) -> Counter:
    """Atom pairs over bucketed atoms: one feature per pair for the lower
    buckets and one for the upper buckets."""
    dm = Chem.GetDistanceMatrix(mol)
    out: Counter = Counter()
    for a, b in combinations(sorted(allowed), 2):
        d = int(dm[a][b])
        if d < 1 or d > max_len:
            continue
        lo_a, hi_a = buckets[a]
        lo_b, hi_b = buckets[b]
        for x, y in ((lo_a, lo_b), (hi_a, hi_b)):
            p, q = sorted((x, y))
            out[f"{p}-{d}-{q}"] += 1
    return out


def _torsions_dual(mol, buckets, allowed) -> Counter:
    out: Counter = Counter()
    for i, j, k, m in _torsion_paths(mol, allowed):
        for idx in (0, 1):  # lower then upper buckets
            seq = tuple(str(buckets[a][idx]) for a in (i, j, k, m))
            canon = min(seq, seq[::-1])
            out["-".join(canon)] += 1
    return out


class SheridanDescriptors:
    """Compute Kearsley descriptor count vectors for a list of SMILES.

    Parameters
    ----------
    descriptors : iterable of str
        Families to compute; any of ap, bp, hp, cp, tt, bt, ht, ct.
    max_path_len : int
        Maximum topological distance for atom pairs.
    strip_salts : bool
        Keep only the largest fragment of each input.
    allow_crippen_hp : bool
        Use RDKit Crippen logP for hp/ht instead of Klopman-Wang.
    standardize : bool
        Neutralise charges and canonicalise tautomers before featurising, so
        that protonation/tautomer variants of a structure give identical
        features. Off by default; slower (tautomer enumeration).
    min_df : int
        Drop feature columns occurring in fewer than ``min_df`` molecules,
        evaluated per ``transform`` call. ``min_df=1`` disables filtering.
    """

    def __init__(
        self,
        descriptors=("ap", "bp", "hp", "cp", "tt", "bt", "ht", "ct"),
        max_path_len: int = 30,
        strip_salts: bool = True,
        allow_crippen_hp: bool = False,
        standardize: bool = False,
        min_df: int = 1,
    ):
        bad = set(descriptors) - set(_PREFIX)
        if bad:
            raise ValueError(f"unknown descriptors: {bad}")
        if min_df < 1:
            raise ValueError("min_df must be >= 1")
        self.descriptors = tuple(descriptors)
        self.max_path_len = max_path_len
        self.strip_salts = strip_salts
        self.min_df = min_df
        self.logp_method = "crippen" if allow_crippen_hp else "kw"
        if allow_crippen_hp:
            warnings.warn("hp/ht use RDKit Crippen logP, not Klopman-Wang.")
        self.standardize = standardize
        self._tautomer = rdMolStandardize.TautomerEnumerator() if standardize else None

    def _standardize(self, mol):
        """Largest fragment, neutralised, canonical tautomer; returns the input
        molecule unchanged if standardisation fails."""
        try:
            mol = rdMolStandardize.Cleanup(mol)
            mol = rdMolStandardize.ChargeParent(mol)
            return self._tautomer.Canonicalize(mol)
        except Exception:
            return mol

    def _prep(self, smiles: str):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None
        if self.standardize:
            mol = self._standardize(mol)
        elif self.strip_salts and "." in smiles:
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
            mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        if mol is None or mol.GetNumAtoms() == 0:
            return None, None
        # strip all H and reparse so features are independent of H representation
        stripped = Chem.RemoveAllHs(mol)
        if stripped.GetNumAtoms() == 0:  # all-hydrogen input -> nothing to type
            return None, None
        canon = Chem.MolToSmiles(stripped)
        return canon, Chem.MolFromSmiles(canon)

    def _counts_for(self, mol) -> dict[str, int]:
        feats: dict[str, int] = {}
        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]

        if {"ap", "tt"} & set(self.descriptors):
            labels = [_carhart_label(a) for a in mol.GetAtoms()]
            if "ap" in self.descriptors:
                self._stash(feats, "ap", _pairs(mol, labels, heavy, self.max_path_len))
            if "tt" in self.descriptors:
                self._stash(feats, "tt", _torsions(mol, labels, heavy))

        if {"bp", "bt"} & set(self.descriptors):
            labels = _bp_labels(mol)
            if "bp" in self.descriptors:
                self._stash(feats, "bp", _pairs(mol, labels, heavy, self.max_path_len))
            if "bt" in self.descriptors:
                self._stash(feats, "bt", _torsions(mol, labels, heavy))

        if {"cp", "ct"} & set(self.descriptors):
            molH = Chem.AddHs(mol)
            AllChem.ComputeGasteigerCharges(molH)
            buckets, allowed = {}, []
            for atom in molH.GetAtoms():
                z = atom.GetAtomicNum()
                is_polar_h = z == 1 and atom.GetNeighbors()[0].GetAtomicNum() != 6
                if z > 1 or is_polar_h:  # heavy atoms plus polar hydrogens
                    q = atom.GetDoubleProp("_GasteigerCharge")
                    if math.isnan(q) or math.isinf(q):
                        q = 0.0
                    buckets[atom.GetIdx()] = _value_buckets(q)
                    allowed.append(atom.GetIdx())
            if "cp" in self.descriptors:
                self._stash(feats, "cp", _pairs_dual(molH, buckets, allowed, self.max_path_len))
            if "ct" in self.descriptors:
                self._stash(feats, "ct", _torsions_dual(molH, buckets, allowed))

        if {"hp", "ht"} & set(self.descriptors):
            buckets = (_crippen_buckets(mol) if self.logp_method == "crippen"
                       else _kw_buckets(mol))
            if "hp" in self.descriptors:
                self._stash(feats, "hp", _pairs_dual(mol, buckets, heavy, self.max_path_len))
            if "ht" in self.descriptors:
                self._stash(feats, "ht", _torsions_dual(mol, buckets, heavy))
        return feats

    @staticmethod
    def _stash(feats, kind, counts):
        pre = _PREFIX[kind]
        for key, n in counts.items():
            feats[f"{pre}_{key}"] = n

    def transform(self, smiles_list) -> pl.DataFrame:
        """Featurise SMILES into a wide polars frame of integer counts: a
        ``SMILES`` column plus one column per feature key. Unparseable inputs are
        kept with their original string and a warning."""
        rows, failed = [], []
        for smi in smiles_list:
            canon, mol = self._prep(smi)
            if mol is None:
                failed.append(smi)
                rows.append({"SMILES": smi})
                continue
            rows.append({"SMILES": canon, **self._counts_for(mol)})
        if failed:
            warnings.warn(f"{len(failed)} SMILES failed to parse: {failed[:5]}"
                          + (" ..." if len(failed) > 5 else ""))
        df = pl.DataFrame(rows, infer_schema_length=None)
        feat_cols = [c for c in df.columns if c != "SMILES"]
        if feat_cols:
            df = df.with_columns(pl.col(feat_cols).fill_null(0).cast(pl.Int32))
            if self.min_df > 1:
                dfreq = df.select([(pl.col(c) != 0).sum().alias(c)
                                   for c in feat_cols]).row(0)
                feat_cols = [c for c, n in zip(feat_cols, dfreq) if n >= self.min_df]
        return df.select(["SMILES", *sorted(feat_cols)])
