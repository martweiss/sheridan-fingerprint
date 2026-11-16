"""Kearsley physicochemical topological descriptors.

Count-based atom-pair and topological-torsion fingerprints under four
atom-typing schemes, after:

    Kearsley, S. K.; Sallamack, S.; Fluder, E. M.; Andose, J. D.; Mosley, R. T.;
    Sheridan, R. P. Chemical Similarity Using Physiochemical Property
    Descriptors. J. Chem. Inf. Comput. Sci. 1996, 36, 118-127.

Eight families are produced (pair / torsion x atom typing):

    ap, tt   element / heavy-neighbour / pi-electron typing (Carhart 1985,
             Nilakantan 1987)
    bp, bt   PATTY binding-property class (script: Kearsley 1996 supplementary
             material; language: Bush & Sheridan, JCICS 1993, 33, 756)
    hp, ht   Klopman-Wang atomic logP, bucketed (Klopman & Wang, JCC 1991, 12, 1025)
    cp, ct   Gasteiger-Marsili partial charge, bucketed (Tetrahedron 1980, 36, 3219)

``SheridanDescriptors().transform(smiles)`` returns a wide polars frame of
integer counts (one column per feature key). The Klopman-Wang logP model and
the Gasteiger-Marsili charge calculation are implemented inline; ``kw_logp``,
``kw_atom_logp`` and ``kw_fragment_counts`` are public. The only dependencies
are rdkit and polars.

Notes
-----
- Atom typing follows Kearsley's preparation of the molecule: the PATTY script
  from their supplementary material assigns each atom an intermediate type
  (binding class, hybridisation, pH-7 formal charge), and the descriptors are
  parsed from that prepared molecule. PATTY sees only non-hydrogen atoms and
  bond orders, and drawn formal charges are ignored, so features do not depend
  on how a group's protonation is drawn.
- ap/tt type atoms as Carhart and Kearsley do: pi electrons are bond-order
  excess on the Kekule structure, overridden where the preparation fixes the
  representation (carboxylate, nitro, sulfonyl, phosphate, amidine, tetrazole
  ...); uncommon elements share the type "Y"; a torsion is four distinct atoms
  (Nilakantan); every atom pair counts unless ``max_path_len`` caps it. This
  reproduces Kearsley's Fig. 1 exactly. RDKit's atom-pair / topological-torsion
  count fingerprints differ in convention: one pi electron for every aromatic
  atom, pi counts as drawn, a closed "torsion" (i-j-k-i) per 3-membered ring,
  and pairs only up to 30 bonds.
- bp/bt use the binding class of the intermediate type. Three rules are made
  independent of the Kekule structure drawn (see ``_BP_RULES``).
- cp/ct apply Gasteiger-Marsili (parameters and procedure of the 1980 paper,
  implemented here) to the prepared molecule: pH-7 formal charges, fractional
  where the script shares a charge over a group, with hydrogens added to
  heteroatoms only; those polar hydrogens count as atoms. Elements outside
  Gasteiger's Table 1 (P, B, Si, Se, metals ...) keep their formal charge and
  exchange none, with a warning. How Kearsley counted hydrogens on atoms with
  a fractional charge, and whether their program gave carbons hydrogens
  internally, is not stated; the reading here is the literal one.
- hp/ht use Klopman-Wang eq. 2 with Table I transcribed in full, bar fragment
  32, which the table prints identically to 17. An atom's logP is its element
  term plus an equal share of each fragment it belongs to (Kearsley); the
  constant and the two compound-type corrections are not spread over atoms.
  This reproduces all 17 predictions of KW's Table III. How the table's
  "double (or conjugated)" bonds are perceived is fixed by the paper's numbers
  for carbon centres and is a literal reading elsewhere.
- A value exactly on a bucket boundary gets the bucket centred on it and the
  next one away from zero; the paper does not specify this case.
- One input gives one row: the largest fragment is kept, where Kearsley
  process every fragment of seven or more heavy atoms separately.
- Hydrogens (including explicit ``[H]``/``[2H]``) are removed before typing.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from itertools import combinations

import polars as pl
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

_PREFIX = {
    "ap": "AP", "bp": "BP", "hp": "HP", "cp": "CP",
    "tt": "TT", "bt": "BT", "ht": "HT", "ct": "CT",
}
_PAIRS = {"ap", "bp", "hp", "cp"}
_TORSIONS = {"tt", "bt", "ht", "ct"}


# --- shared property buckets (cp/ct and hp/ht) ----------------------------
# Overlapping bucket scheme for partial charge and atomic logP (Kearsley 1996,
# Methods); each value falls in a lower and an upper bucket.
#   1: <=-0.50   2: -0.75..-0.25   3: -0.50..0.00   4: -0.25..0.25
#   5: 0.00..0.50   6: 0.25..0.75   7: >=0.50
_PROPERTY_BUCKETS = [
    (1, -math.inf, -0.50), (2, -0.75, -0.25), (3, -0.50, 0.00),
    (4, -0.25, 0.25), (5, 0.00, 0.50), (6, 0.25, 0.75), (7, 0.50, math.inf),
]


def _value_buckets(v: float) -> tuple[int, int]:
    """Lower and upper bucket index for a charge or logP value."""
    hits = [idx for idx, lo, hi in _PROPERTY_BUCKETS if lo <= v <= hi]
    if len(hits) == 3:
        # exactly on a shared boundary (e.g. 0.0 touches 3, 4 and 5): keep the
        # bucket centred on v and its neighbour away from zero, so the two
        # buckets stay adjacent. The paper does not say which neighbour; this
        # choice honours its "-0.50 or below" (1) and "0.50 or above" (7).
        hits = hits[:2] if v < 0 else hits[1:]
    return min(hits), max(hits)


# --- Klopman-Wang atomic logP (hp/ht) -------------------------------------
# Klopman & Wang, J. Comput. Chem. 1991, 12, 1025-1032. Molecular logP (eq. 2):
#     logP = 0.259 + sum_i coeff_i * f_i
# f_i is the number of atoms of an element (class A), the number of atoms at
# the centre of a star fragment (class B), or 1 for a saturated-hydrocarbon or
# amino-acid molecule (class C).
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

# Class B: the star-centred fragments of Table I -- a centre atom and its first
# neighbours -- in a notation that mirrors the drawings. The first symbol is
# the centre; then, per drawn neighbour:
#   ~X   wavy line to X: "a double (or conjugated) bond between the two atoms"
#   -X   single bond to X
#   -X*  single bond to an X that is itself unsaturated (drawn "X~~~")
#   #X   triple bond to X
# "~C" is a wavy line whose far end the table leaves unlabelled. Open valencies
# are not listed: they "could be filled by any appropriate atom".
# Fragment 32 is omitted: Table I prints it exactly like 17, and the paper's
# worked example (pipamazine) shows that environment contributes nothing, so
# what 32 stands for cannot be recovered from the paper.
_KW_TABLE = {
    11: "C ~C -N", 12: "C ~N", 13: "C ~C -O", 14: "C ~O", 15: "C ~C -F",
    16: "C ~P", 17: "C ~C -S", 18: "C ~S", 19: "C ~C -Cl", 20: "C ~C -Br",
    21: "C ~C -I", 22: "C #N", 23: "N -N", 24: "N -N*", 25: "N -O",
    26: "N -P*", 27: "N -S", 28: "N -S*", 29: "N ~C -N", 30: "N ~N",
    31: "N ~C -O", 33: "O -N", 34: "O -N*", 35: "O -P*", 36: "O ~N",
    37: "O ~P", 38: "O ~S", 39: "F -S*", 40: "P ~O", 41: "S -P*",
    42: "S -S", 43: "S ~O", 44: "S ~P", 45: "C ~C -N -N", 46: "C ~N -N",
    47: "C ~N -N*", 48: "C ~N -O", 49: "C ~N -S", 50: "C ~N -Cl", 51: "C ~N -Br",
    52: "C ~N -I", 53: "C ~O -N", 54: "C ~O -N*", 55: "C ~O -O", 56: "C ~O -S",
    57: "C ~S -N", 58: "C ~S -N*", 59: "C ~C -Cl -Cl", 60: "C ~C -Br -N",
    61: "C #N -N*", 62: "N -O -O", 63: "N ~N -N", 64: "N ~N -N*", 65: "N ~O -N",
    66: "N ~O ~O", 67: "S -N* -N*", 68: "S ~O ~O", 69: "C ~N -N* -N",
    70: "C ~N -N* -S", 71: "C ~N -N* -Cl", 72: "C ~N -N* -Br", 73: "C ~N -N -O",
    74: "C ~N -N -S", 75: "C ~N -N -Cl", 76: "C ~N -N -Br", 77: "C ~O -N -N",
    78: "C ~O -N -N*", 79: "C ~O -N -O", 80: "C ~S -N -N", 81: "C ~S -S -N*",
    82: "N ~O ~O -N", 83: "N ~O ~O -O", 84: "P ~O -O -O", 85: "P ~O -N -N -O",
    86: "P ~O -O -O -O",
}
# Eq. 2: the 29 fragments the regression kept (the rest contribute nothing, but
# still claim their centre atom).
_KW_FRAGMENT_COEFF = {
    12: -0.150, 13: 0.461, 14: 0.0426, 15: -0.248, 25: 0.730, 27: -0.897,
    28: 0.494, 29: 3.344, 30: 1.261, 32: 1.453, 36: 1.330, 40: -2.257,
    41: 2.511, 43: -1.749, 46: 0.460, 47: 0.889, 53: 0.196, 55: 0.931,
    57: -1.235, 61: 1.488, 63: 0.462, 65: 0.744, 69: 1.630, 73: 1.776,
    77: 1.237, 79: 0.880, 82: 0.907, 83: 1.672, 86: 1.807,
}
_KW_F87_SAT_HC = 1.468       # class C: saturated aliphatic hydrocarbon
_KW_F88_AMINO_ACID = -2.180  # class C: amino acid (zwitterion)
# an alpha-amino acid with a basic nitrogen; an acylated N (peptide, penicillin)
# is not zwitterionic, and KW's penicillin predictions carry no correction
_KW_AMINO_ACID = Chem.MolFromSmarts(
    "[NX3,NX4+;!$(N=*);!$(N-[#6,#15,#16]=[O,S,N])][CX4][CX3](=[OX1])[OX2H1,OX1-]")
_KW_FLAGGED = (7, 15, 16)    # the elements Table I draws with a trailing wavy line


def _kw_parse(spec: str):
    """Fragment notation -> (centre Z, wavy Counter, single Counter, triple
    Counter); single-bonded neighbours are keyed (Z, unsaturated)."""
    z = Chem.GetPeriodicTable().GetAtomicNumber
    centre, *drawn = spec.split()
    wavy, single, triple = Counter(), Counter(), Counter()
    for tok in drawn:
        if tok[0] == "~":
            wavy[z(tok[1:])] += 1
        elif tok[0] == "#":
            triple[z(tok[1:])] += 1
        else:
            single[(z(tok[1:].rstrip("*")), tok.endswith("*"))] += 1
    return z(centre), wavy, single, triple


def _kw_specificity(fid: int, frag) -> tuple[int, int, int]:
    """Order in which fragments compete for a centre: most labelled
    heteroatoms first, then most unsaturation marks, then table order."""
    _centre, wavy, single, triple = frag
    labels = (sum(n for z, n in wavy.items() if z != 6)
              + sum(single.values()) + sum(triple.values()))
    marks = sum(n for (_z, starred), n in single.items() if starred)
    return (-labels, -marks, fid)


_KW_FRAGMENTS = {fid: _kw_parse(spec) for fid, spec in _KW_TABLE.items()}
# centre atomic number -> its fragments, most specific first
_KW_BY_CENTRE: dict[int, list[int]] = {}
for _fid in sorted(_KW_FRAGMENTS, key=lambda fid: _kw_specificity(fid, _KW_FRAGMENTS[fid])):
    _KW_BY_CENTRE.setdefault(_KW_FRAGMENTS[_fid][0], []).append(_fid)


def _kw_is_sat_hydrocarbon(mol) -> bool:
    """True for a fully saturated aliphatic hydrocarbon."""
    if any(a.GetAtomicNum() not in (1, 6) for a in mol.GetAtoms()):
        return False
    return all(b.GetBondType() == Chem.BondType.SINGLE for b in mol.GetBonds())


def _kw_bonding(mol):
    """Per-atom unsaturation and per-bond class for fragment perception.

    An atom is unsaturated if it has a multiple bond in the Kekule structure
    (so a lone-pair-donating ring atom -- pyrrole N, furan O, thiophene S -- is
    not), or takes part in a dative X(+)-O(-) bond, which is read as X=O.
    Bond classes: "t" triple; "d" double or dative; "a" aromatic ring bond
    between two unsaturated atoms; "s" anything else.
    """
    kek = Chem.Mol(mol)
    Chem.Kekulize(kek, clearAromaticFlags=True)

    def dative(b):
        for x, o in ((b.GetBeginAtom(), b.GetEndAtom()), (b.GetEndAtom(), b.GetBeginAtom())):
            if (x.GetFormalCharge() > 0 and o.GetFormalCharge() < 0
                    and o.GetAtomicNum() in (8, 16) and o.GetDegree() == 1):
                return True
        return False

    unsat = [any(b.GetBondTypeAsDouble() >= 2 or dative(b) for b in a.GetBonds())
             for a in kek.GetAtoms()]
    kinds = {}
    for b, kb in zip(mol.GetBonds(), kek.GetBonds()):
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if b.GetBondType() == Chem.BondType.TRIPLE:
            kind = "t"
        elif b.GetIsAromatic():
            kind = "a" if unsat[i] and unsat[j] else "s"
        elif kb.GetBondTypeAsDouble() == 2 or dative(kb):
            kind = "d"
        else:
            kind = "s"
        kinds[(i, j)] = kinds[(j, i)] = kind
    return unsat, kinds


def _kw_environments(atom, unsat, kinds):
    """The ways a centre's neighbours can be read as (wavy, single, triple)
    counters.

    A fragment shows one conjugated partner for its centre. Table II and the
    paper's predictions fix which: a double-bonded heteroatom if there is one
    (all of them, for S(=O)2 or NO2); else a heteroatom across an aromatic
    bond (both carbons next to a pyridine N are fragment 12); else an
    unsaturated N/P/S on a single bond (the aryl carbon of an aryl-P=O is
    fragment 16); else a carbon. Equivalent candidates are each tried.
    """
    i = atom.GetIdx()
    nbrs = [(n.GetIdx(), n.GetAtomicNum(), kinds[(i, n.GetIdx())])
            for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
    hetero = lambda z: z != 6
    double = [j for j, z, k in nbrs if k == "d" and hetero(z)]
    if double:
        choices = [tuple(double)]
    else:
        ring = [(j,) for j, z, k in nbrs if k == "a" and hetero(z)]
        conj = [(j,) for j, z, k in nbrs
                if k == "s" and unsat[i] and unsat[j] and z in _KW_FLAGGED]
        carbon = [(j,) for j, z, k in nbrs if k in "da" and z == 6]
        choices = ring or conj or carbon[:1] or [()]
    for chosen in choices:
        wavy, single, triple = Counter(), Counter(), Counter()
        for j, z, k in nbrs:
            if j in chosen:
                wavy[z] += 1
            elif k == "t":
                triple[z] += 1
            else:
                single[(z, z in _KW_FLAGGED and unsat[j])] += 1
        yield wavy, single, triple


def _kw_fits(frag, wavy, single, triple) -> bool:
    """True if every neighbour the fragment draws is present; neighbours it
    does not draw are its open valencies. A fragment drawn with single bonds
    only is for a centre with no multiple bond."""
    _centre, f_wavy, f_single, f_triple = frag
    if not f_wavy and not f_triple and (wavy or triple):
        return False
    return (not f_wavy - wavy) and (not f_single - single) and (not f_triple - triple)


def _kw_fragment_assignment(mol) -> dict[int, tuple[int, float]]:
    """Map each atom at the centre of a Table I fragment to (fragment id,
    eq. 2 coefficient). An atom takes the most specific fragment that fits."""
    unsat, kinds = _kw_bonding(mol)
    assigned: dict[int, tuple[int, float]] = {}
    for atom in mol.GetAtoms():
        candidates = _KW_BY_CENTRE.get(atom.GetAtomicNum())
        if not candidates:
            continue
        best = None
        for env in _kw_environments(atom, unsat, kinds):
            for fid in candidates:
                frag = _KW_FRAGMENTS[fid]
                if _kw_fits(frag, *env):
                    key = _kw_specificity(fid, frag)
                    if best is None or key < best:
                        best = key
                    break
        if best is not None:
            assigned[atom.GetIdx()] = (best[2], _KW_FRAGMENT_COEFF.get(best[2], 0.0))
    return assigned


def kw_fragment_counts(mol) -> Counter:
    """Count of each eq. 2 star fragment present, keyed by fragment id (the
    paper's f_11 ... f_86 that carry a coefficient)."""
    out: Counter = Counter()
    for _center, (fid, coeff) in _kw_fragment_assignment(mol).items():
        if coeff:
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
# Transcription of the PATTY script Kearsley et al. deposited as supplementary
# material ("PATTY script for intermediate types", JCICS 1996, 36, 118). The
# PATTY language is described in Bush & Sheridan, JCICS 1993, 33, 756, whose
# Fig. 2 is an earlier version of the same script. Classes:
#   1 cation  2 anion  3 donor  4 acceptor  5 polar  6 hydrophobe  7 other
#
# PATTY sees only non-hydrogen atoms and bond orders: "x<n>" is the number of
# heavy neighbours (SMARTS D<n>) and drawn formal charges are ignored, so a
# group gets the same class whether it is drawn neutral or ionised. The typer
# therefore needs a molecule without explicit hydrogens.
#
# PATTY properties, as recursive SMARTS on RDKit's aromatic model. An aromatic
# atom is sp2 if it has a double bond in the Kekule structure, i.e. unless it
# donates a lone pair (pyrrole-type N, furan O, thiophene S).
_SP2 = "$([$(*=*),c,$([n;!$([nX3;+0]);!$([nX2;-])]),$([o,s;+])])"   # *=* ? sp2 sp2
_SP = "$([$(*#*),$(*(=*)=*)])"                         # *#* ? sp sp ; *=*=* ? * sp *
_SP3 = f"$([!{_SP2};!{_SP}])"                          # !sp2,sp ? sp3
_CONJ = f"$(*-,:[{_SP2},{_SP}])"                       # *-sp2,sp ? conj *
_RES = f"$([{_SP2},{_SP},$([#7,#8,#16;{_SP3};{_CONJ}])])"  # sp,sp2 ; N,O,S&sp3&conj ? res
_AR5 = f"$([{_RES}]1~[{_RES}]~[{_RES}]~[{_RES}]~[{_RES}]1)"
_AR6 = f"$([{_RES}]1~[{_RES}]~[{_RES}]~[{_RES}]~[{_RES}]~[{_RES}]1)"
_AR = f"$([{_AR5},{_AR6}])"                            # ar5,ar6 ? ar
_NAMIDE = ("$([$([#7]-,:[#6,#15,#16]=[#8,#16]),"       # N-C=O,S ; N-P=O,S ; N-S=O,S
           "$([#7]-[#15D4]-[#8,#16;D1]),"              # N-P&x4-O,S&x1
           "$([#7]-[#16;D3,D4]-[#8,#16;D1])])")        # N-S&x3,x4-O,S&x1
_CX = "$([#6](=[#8,#16])-[#8,#16;D1])"                 # C(=O,S)(-O,S&x1) ? cx
_OS1 = "[#8,#16;D1]"                                   # O,S&x1
_AMINE = f"[#7;{_SP3};!{_AR};!{_NAMIDE}]"              # N&sp3!ar,namide
_IMINE = f"[#7;D1,D2;!{_AR};!{_CONJ}]"                 # N&x1,x2!ar,conj

# Type-setting rules, applied in order; a later rule overwrites an earlier one.
# Each is (SMARTS, {match index: intermediate type}), with the PATTY source
# line alongside. The numbers are Kearsley's intermediate types verbatim: the
# units digit is the binding class used here; a tens digit carries the
# hybridisation / fractional formal charge of their pH-7 charge preparation,
# which this module does not reproduce.
#
# Three rules are written so they do not depend on which Kekule structure is
# drawn, where PATTY's own pattern does: tetrazole (PATTY lists both
# tautomers), imidazole, and the enol-enone "resonant oxygens" (their C=C may
# be an aromatic bond here).
_BP_RULES: list[tuple[str, dict[int, int]]] = [
    ("[#8D1]-*", {0: 5}),                                      # O&x1-* > 5 *
    ("[F,Cl,Br,I]~[#8D1]", {0: 77, 1: 84}),                    # hal~O&x1 > 77 84
    ("[F,Cl,Br,I]~[#16D1]", {0: 77, 1: 86}),                   # hal~S&x1 > 77 86
    # special nitrogen properties
    (f"[#7;D1;{_SP}]", {0: 4}),                                # N&x1&sp > 4
    (f"[#7;D2;{_SP2}]", {0: 4}),                               # N&x2&sp2 > 4
    (f"[#7;D1;{_SP2}]", {0: 5}),                               # N&x1&sp2 > 5
    ("*=[#7D2]=[#7D1]", {1: 7, 2: 4}),                         # *=N&x2=N&x1 > * 7 4
    # quaternary nitrogen, P, As and exceptions
    (f"[#7,#15,#33;D4;{_SP3}]", {0: 1}),                       # N,P,As&x4&sp3 > 1
    (f"[#7,#15,#33;D4;{_SP3}]-[#8D1]", {0: 7, 1: 84}),         # N,P,As&x4&sp3-O&x1 > 7 84
    (f"[#7,#15,#33;D4;{_SP3}]-[#16D1]", {0: 7, 1: 86}),        # N,P,As&x4&sp3-S&x1 > 7 86
    ("[#7,#15,#33;D3,D4]=[#8]", {0: 77, 1: 84}),               # N,P,As&x3,x4=O > 77 84
    ("[#7,#15,#33;D3,D4]=[#16]", {0: 77, 1: 86}),              # N,P,As&x3,x4=S > 77 86
    # sp3 amines and exceptions
    (f"[#7;D1,D2,D3;{_SP3};!{_CONJ}]", {0: 1}),                # N&x1,x2,x3&sp3!conj > 1
    (f"[#7;D1,D2;{_SP3};!{_CONJ}]-[#7;{_CONJ}]", {0: 3}),      # N&x1,x2&sp3!conj-N&conj > 3 *
    (f"[#7;D3;{_SP3};!{_CONJ}]-[#7;{_CONJ}]", {0: 7}),         # N&x3&sp3!conj-N&conj > 7 *
    # conjugated N's
    (f"[#7;D1,D2;{_SP3};{_CONJ}]", {0: 3}),                    # N&x1&sp3&conj > 3 ; N&x2&sp3&conj > 3
    (f"[#7;D3;{_SP3};{_CONJ}]", {0: 7}),                       # N&x3&sp3&conj > 7
    # conjugated sp3 N's that are basic
    (f"[#6;D3;{_SP2}](={_IMINE})-{_AMINE}", {1: 11, 2: 11}),   # C&x3&sp2(=N&x1,x2!ar,conj)-N&sp3!ar,namide > * 11 11
    (f"{_AMINE}-[#6](={_IMINE})-{_AMINE}",                     # N&sp3!ar,namide-C(=N&x1,x2!ar,conj)-N&sp3!ar,namide
     {0: 21, 1: 7, 2: 21, 3: 21}),                             #   > 21 7 21 21
    # trisubstituted sp2 amines are cations, with exceptions
    (f"[#7,#15,#33;D3;{_SP2}]", {0: 1}),                       # N,P,As&x3&sp2 > 1
    (f"[#7,#15,#33;D3;{_SP2}]-[#8D1]", {0: 7, 1: 84}),         # N,P,As&x3&sp2-O&x1 > 7 84
    (f"[#7,#15,#33;D3;{_SP2}]-[#16D1]", {0: 7, 1: 86}),        # N,P,As&x3&sp2-S&x1 > 7 86
    (f"[#7;D3;{_SP2}](=[#8])-[#8D1]", {0: 77, 1: 84, 2: 84}),  # N&x3&sp2(=O)-O&x1 > 77 84 84
    (f"[#7;D3;{_SP}](=[#8])=[#8]", {0: 77, 1: 84, 2: 84}),     # N&x3&sp(=O)=O > 77 84 84
    # trisubstituted oxygens, sulfurs and exceptions
    (f"[#8,#16;D3;{_SP3}]", {0: 1}),                           # O,S&x3&sp3 > 1
    (f"[#8,#16;D2;{_SP2}]", {0: 1}),                           # O,S&x2&sp2 > 1
    (f"[#16;D3,D4;{_SP3}]-[#8D1]", {0: 7, 1: 84}),             # S&x3,x4&sp3-O&x1 > 7 84
    (f"[#16;D3,D4;{_SP3}]-[#16D1]", {0: 7, 1: 86}),            # S&x3,x4&sp3-S&x1 > 7 86
    (f"[#16;D3,D4;{_SP2},{_SP}]=[#8]", {0: 77, 1: 84}),        # S&x3,x4&sp2,sp=O > 77 84
    (f"[#16;D3,D4;{_SP2},{_SP}]=[#16]", {0: 77, 1: 86}),       # S&x3,x4&sp2,sp=S > 77 86
    # miscellaneous anions
    (f"[#16D1]-[{_AR6}]", {0: 2}),                             # S&x1-ar6 > 2 *
    (f"[#6D3](=[#8,#16])-{_OS1}", {0: 7, 1: 32, 2: 32}),       # C&x3(=O,S)-O,S&x1 > 7 32 32
    (f"[#15,#33;D3,D4](~{_OS1})~{_OS1}", {0: 77, 1: 32, 2: 32}),  # P,As&x3,x4(~O,S&x1)~O,S&x1 > 77 32 32
    (f"[#15,#33;D4](~{_OS1})(~{_OS1})~{_OS1}",                 # P,As&x4(~O,S&x1)(~O,S&x1)~O,S&x1
     {0: 77, 1: 62, 2: 62, 3: 62}),                            #   > 77 62 62 62
    (f"[#16,#34;D3](~{_OS1})~{_OS1}", {0: 77, 1: 32, 2: 32}),  # S,Se&x3(~O,S&x1)~O,S&x1 > 77 32 32
    (f"[#16,#34;D4](~{_OS1})(~{_OS1})~{_OS1}",                 # S,Se&x4(~O,S&x1)(~O,S&x1)~O,S&x1
     {0: 77, 1: 42, 2: 42, 3: 42}),                            #   > 77 42 42 42
    (f"[#6;D3;{_SP2}]1(~[#8D1])~[#7D2]~[#8]~*~*~1",            # C&x3&sp2(~O&x1)~N&x2~O~*~*~@1
     {0: 6, 1: 32, 2: 32, 3: 4}),                              #   > 6 32 32 4 * *
    ("[#6]1~[#7D2]~[#7D2]~[#7D2]~[#7D2]~1",                    # C=N&x2-N&x2=N&x2-N&x2-@1 (and tautomer)
     {0: 6, 1: 52, 2: 52, 3: 52, 4: 52}),                      #   > 6 52 52 52 52
    # miscellaneous tautomers and borderline ionizations
    (f"[#7;D2;{_SP2}]1~[#6;D3;{_SP2}](-[#7D1])~[#7;D2;{_SP2}]~[#6;D3;{_SP2}](-[#7D1])~*~*~1",
     {0: 5, 2: 3, 3: 5, 5: 3}),                                # diaminopyrimidine > 5 * 3 5 * 3 * *
    (f"[#7;D2;{_SP3}]1~[#6;{_SP2}]~[#7;D2;{_SP2}]~[#6;{_SP2}]~[#6;{_SP2}]~1",
     {0: 5, 2: 5}),                                            # N&x2&sp3-C=N&x2-C=C-@1 > 5 * 5 * *
    (f"*-[#16,#15;D4](~{_OS1})(~{_OS1})~[#7D1]",               # *-S,P&x4(~O,S&x1)(~O,S&x1)~N&x1
     {1: 77, 2: 84, 3: 84, 4: 85}),                            #   > * 77 84 84 85
    (f"*-[#16,#15;D4](~{_OS1})(~{_OS1})-[#7D2]-[{_SP2},{_SP}]",  # *-S,P&x4(~O,S&x1)(~O,S&x1)-N&x2-sp2,sp
     {1: 77, 2: 84, 3: 84, 4: 5}),                             #   > * 77 84 84 5 *
    (f"[#8D1]-[#6;!{_CX}]=,:[{_SP2}]-,:[#6;!{_CX}]=[#8]",      # O&x1-C!cx=sp2-C!cx=O > 5 * * * 5
     {0: 5, 4: 5}),
    (f"[#8D1]-[#6;{_AR6}]~[{_AR6}]~[#6;{_AR6}]=[#8D1]",        # O&x1-C&ar6~ar6~C&ar6=O&x1 > 5 * * 5
     {0: 5, 3: 5}),
    (f"[#8D1]-[#6;{_AR6}]~[{_AR6}]~[{_AR6}]~[{_AR6}]~[#6;{_AR6}]=[#8D1]",
     {0: 5, 5: 5}),                                            # O&x1-C&ar6~ar6~ar6~ar6~C&ar6=O&x1 > 5 * * * * 5
    (f"[#6;{_AR6}]1(~[#8D1])~[{_AR6}]~[#6;{_AR6}](~[#8D1])~[{_AR6}]~[#6;{_AR6}](~[#8D1])~[{_AR6}]~1",
     {1: 5, 4: 5, 7: 5}),                                      # C&ar6(~O&x1)~ar6~C&ar6(~O&x1)~ar6~C&ar6(~O&x1)~ar6~@1
    # fixups for "buried" atoms
    (f"[#6;D3;{_SP2}]~[#7,#8]", {0: 7}),                       # C&x3&sp2~neg > 7 *  (flat C with >= 1 N/O)
    (f"[#6;D2;{_SP}]~[#7,#8]", {0: 7}),                        # C&x2&sp~neg > 7 *
    (f"[#16;D2;{_SP}]~[#7,#8]", {0: 87}),                      # S&x2&sp~neg > 87 *
    (f"[#7;D2;{_SP}]", {0: 7}),                                # N&x2&sp > 7
]
_BP_COMPILED = [(Chem.MolFromSmarts(s), a) for s, a in _BP_RULES]

# Default types: * > 7 ; O > 4 ; N > 3 ; C, Si, Se, S, P, As > 6 ; hal&x1 > 6
_BP_DEFAULT = {8: 4, 7: 3, 6: 6, 14: 6, 34: 6, 16: 6, 15: 6, 33: 6}
_BP_HALOGENS = {9, 17, 35, 53}


def _patty_types(mol: Chem.Mol) -> list[int]:
    """Per-atom PATTY intermediate type, for a molecule without explicit
    hydrogens."""
    types = [6 if a.GetAtomicNum() in _BP_HALOGENS and a.GetDegree() == 1
             else _BP_DEFAULT.get(a.GetAtomicNum(), 7)
             for a in mol.GetAtoms()]
    for patt, assign in _BP_COMPILED:
        # every mapping, not one per atom set: PATTY applies a rule to each way
        # the pattern fits
        for match in mol.GetSubstructMatches(patt, uniquify=False):
            for pos, ty in assign.items():
                types[match[pos]] = ty
    return types


def _bp_labels(mol: Chem.Mol, types: list[int] | None = None) -> list[str]:
    """Per-atom binding-property class (units digit of the intermediate type)
    as a string label."""
    return [str(t % 10) for t in (_patty_types(mol) if types is None else types)]


# --- prepared representation (ap/tt pi counts, cp/ct charges) -------------
# Kearsley use the intermediate types to "fix the chemical representation" of
# a molecule before it is parsed into descriptors: drawings differ (dative
# bonds), carry artificial asymmetries ("both oxygens in a carboxylate should
# be sp2 even though the bonds are drawn differently"), and their formal
# charges are ignored in favour of the ionisation state at physiological pH.
# The tens digit of an intermediate type gives (pi electrons, formal charge),
# per the script's header:
#   1 = pc(1/2)   2 = pc(1/3)                              -> pi 0
#   3 = pc(-1/2)  4 = pc(-1/3)  5 = pc(-1/4)  6 = pc(-2/3) -> pi 1
#   7 = pi(0), fc(0)            8 = pi(1), fc(0)
# Without a tens digit the pi count is that of the drawn structure, and the
# formal charge is +1 for a cation (class 1), -1 for an anion (class 2), else 0.
_PATTY_FLAGS = {
    1: (0, 1 / 2), 2: (0, 1 / 3),
    3: (1, -1 / 2), 4: (1, -1 / 3), 5: (1, -1 / 4), 6: (1, -2 / 3),
    7: (0, 0.0), 8: (1, 0.0),
}


def _num_pi_electrons(atom: Chem.Atom) -> int:
    """Number of pi electrons on an atom of a Kekule structure: bond-order
    excess over its heavy neighbours (Carhart: "the sum of the bond orders
    minus the number of neighbors")."""
    return int(sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())) - atom.GetDegree()


def _prepared_atoms(mol: Chem.Mol, types: list[int]) -> tuple[list[int], list[float]]:
    """Per-atom pi-electron count and pH-7 formal charge of the prepared
    molecule.

    Pi electrons of the drawn structure are counted on its Kekule form, so an
    aromatic atom that donates a lone pair (pyrrole N, furan O, thiophene S)
    has none -- Kearsley Fig. 1 writes the ring N-H of a pyridone as "NX2".
    """
    kek = Chem.Mol(mol)
    Chem.Kekulize(kek, clearAromaticFlags=True)
    pis, charges = [], []
    for atom, t in zip(kek.GetAtoms(), types):
        flag = _PATTY_FLAGS.get(t // 10)
        if flag is not None:
            pi, fc = flag
        else:
            pi = _num_pi_electrons(atom)
            fc = {1: 1.0, 2: -1.0}.get(t % 10, 0.0)
        pis.append(pi)
        charges.append(fc)
    return pis, charges


# --- Carhart atom typing (ap/tt) ------------------------------------------
# Carhart et al. 1985: element, number of non-hydrogen neighbours, number of
# bonding pi electrons. Only the 13 common elements are distinguished; any
# other is the generic "Y".
_CARHART_ELEMENTS = {5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53}


def _carhart_labels(mol: Chem.Mol, pis: list[int] | None = None) -> list[str]:
    """Carhart atom type per atom: element, heavy-neighbour count, pi-electron
    count of the prepared molecule."""
    if pis is None:
        pis, _ = _prepared_atoms(mol, _patty_types(mol))
    return [
        f"{a.GetSymbol() if a.GetAtomicNum() in _CARHART_ELEMENTS else 'Y'}"
        f"{a.GetDegree()}.{pi}"
        for a, pi in zip(mol.GetAtoms(), pis)
    ]


# --- Gasteiger-Marsili partial charges (cp/ct) ----------------------------
# Gasteiger & Marsili, Tetrahedron 1980, 36, 3219: iterative partial
# equalization of orbital electronegativity (PEOE). Orbital electronegativity
# depends on the atom's total charge Q (eq. 2):
#     chi = a + b*Q + c*Q^2
# Table 1 parameters, keyed by (atomic number, hybridisation), where
# hybridisation is the number of pi electrons capped at the entries the table
# has (0 = sp3, 1 = sp2, 2 = sp). Elements absent from Table 1 have no entry.
_GM_PARAMS = {
    (1, 0): (7.17, 6.24, -0.56),
    (6, 0): (7.98, 9.18, 1.88), (6, 1): (8.79, 9.32, 1.51), (6, 2): (10.39, 9.45, 0.73),
    (7, 0): (11.54, 10.82, 1.36), (7, 1): (12.87, 11.15, 0.85), (7, 2): (15.68, 11.7, -0.27),
    (8, 0): (14.18, 12.92, 1.39), (8, 1): (17.07, 13.79, 0.47),
    (9, 0): (14.66, 13.85, 2.31),
    (17, 0): (11.00, 9.69, 1.35),
    (35, 0): (10.08, 8.47, 1.16),
    (53, 0): (9.90, 7.96, 0.96),
    (16, 0): (10.14, 9.13, 1.38),
}
_GM_H_CATION = 20.02  # chi+ of hydrogen, used in place of a + b + c
_GM_ITERATIONS = 6    # "it suffices to terminate ... with the sixth iteration step"


def _gm_params(z: int, pi: int) -> tuple[float, float, float] | None:
    """Table 1 parameters for an element at the nearest tabulated
    hybridisation, or None for an element the table lacks."""
    for hyb in range(min(pi, 2), -1, -1):
        if (z, hyb) in _GM_PARAMS:
            return _GM_PARAMS[(z, hyb)]
    return None


def _peoe(params, bonds, charges) -> list[float]:
    """Gasteiger-Marsili charges (eqs. 2, 9, 10).

    ``params`` holds (a, b, c, chi+) per atom, or None for an atom without
    parameters, which then exchanges no charge; ``bonds`` lists each bonded
    pair once; ``charges`` are the starting (formal) charges.
    """
    q = list(charges)
    for step in range(1, _GM_ITERATIONS + 1):
        chi = [None if p is None else p[0] + p[1] * qi + p[2] * qi * qi
               for p, qi in zip(params, q)]
        dq = [0.0] * len(q)
        for i, j in bonds:
            if chi[i] is None or chi[j] is None:
                continue
            # electrons move to the more electronegative atom; the shift is
            # scaled by chi+ of the atom giving them up (eq. 8)
            donor = i if chi[i] < chi[j] else j
            shift = (chi[j] - chi[i]) / params[donor][3] * 0.5 ** step
            dq[i] += shift
            dq[j] -= shift
        q = [qi + d for qi, d in zip(q, dq)]
    return q


def _kearsley_charges(mol: Chem.Mol, pis: list[int], formal: list[float]):
    """Kearsley's charge calculation: explicit hydrogens are added to
    heteroatoms "based on element, hybridization, and formal charge" (a
    tertiary amine with a formal charge of +1 receives one), then
    Gasteiger-Marsili is applied starting from the pH-7 formal charges.
    Carbons carry no hydrogens in this calculation.

    Returns the molecule with those polar hydrogens appended (unsanitized;
    heavy-atom indices unchanged), the charge of each of its atoms, and the
    symbols of any elements lacking Gasteiger parameters.
    """
    table = Chem.GetPeriodicTable()
    molh = Chem.RWMol(mol)
    # the copy inherits mol's cached distance matrix, which is the wrong size
    # once hydrogens are appended
    molh.ClearComputedProps()
    zs = [a.GetAtomicNum() for a in mol.GetAtoms()]
    hyb, q0 = list(pis), list(formal)
    for atom, pi, fc in zip(mol.GetAtoms(), pis, formal):
        z = atom.GetAtomicNum()
        if z == 6 or z in _BP_HALOGENS:   # carbons, and halogens / halide ions, get none
            continue
        # a fractional charge is shared over a resonant group whose pi flag
        # already accounts for it; only a whole charge changes the H count
        valence = table.GetDefaultValence(z) + (int(fc) if fc in (1.0, -1.0) else 0)
        for _ in range(max(0, valence - atom.GetDegree() - pi)):
            h = molh.AddAtom(Chem.Atom(1))
            molh.AddBond(atom.GetIdx(), h, Chem.BondType.SINGLE)
            zs.append(1)
            hyb.append(0)
            q0.append(0.0)
    params, missing = [], set()
    for z, pi in zip(zs, hyb):
        abc = _gm_params(z, pi)
        if abc is None:
            missing.add(table.GetElementSymbol(z))
            params.append(None)
        else:
            params.append((*abc, _GM_H_CATION if z == 1 else sum(abc)))
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molh.GetBonds()]
    return molh, _peoe(params, bonds, q0), sorted(missing)


# --- pair / torsion enumeration -------------------------------------------
def _max_distance(mol, max_len) -> int:
    """Largest pair distance to keep: the cap, or -- with no cap -- the longest
    path a molecule of this size can have, which still excludes the "infinite"
    distance between atoms of different fragments."""
    return mol.GetNumAtoms() - 1 if max_len is None else max_len


def _pairs(mol, labels, allowed, max_len) -> Counter:
    dm = Chem.GetDistanceMatrix(mol)
    max_len = _max_distance(mol, max_len)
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
    max_len = _max_distance(mol, max_len)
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
    max_path_len : int, optional
        Maximum topological distance for atom pairs. The default, None, keeps
        every pair, as in the paper ("a molecule with n atoms will have
        n(n-1)/2 atom pairs"); RDKit's atom-pair fingerprint stops at 30.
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
        max_path_len: int | None = None,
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

        if {"ap", "tt", "bp", "bt", "cp", "ct"} & set(self.descriptors):
            types = _patty_types(mol)
            pis, formal = _prepared_atoms(mol, types)

        if {"ap", "tt"} & set(self.descriptors):
            labels = _carhart_labels(mol, pis)
            if "ap" in self.descriptors:
                self._stash(feats, "ap", _pairs(mol, labels, heavy, self.max_path_len))
            if "tt" in self.descriptors:
                self._stash(feats, "tt", _torsions(mol, labels, heavy))

        if {"bp", "bt"} & set(self.descriptors):
            labels = _bp_labels(mol, types)
            if "bp" in self.descriptors:
                self._stash(feats, "bp", _pairs(mol, labels, heavy, self.max_path_len))
            if "bt" in self.descriptors:
                self._stash(feats, "bt", _torsions(mol, labels, heavy))

        if {"cp", "ct"} & set(self.descriptors):
            # heavy atoms plus the polar hydrogens of the prepared molecule
            molH, charges, missing = _kearsley_charges(mol, pis, formal)
            if missing:
                warnings.warn("No Gasteiger-Marsili parameters for "
                              f"{', '.join(missing)}: these atoms keep their formal "
                              "charge and exchange none with their neighbours "
                              "(cp/ct).")
            buckets = {i: _value_buckets(q) for i, q in enumerate(charges)}
            allowed = list(buckets)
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
        if not rows:  # empty input: no rows to infer the SMILES column from
            return pl.DataFrame(schema={"SMILES": pl.String})
        df = pl.DataFrame(rows, infer_schema_length=None)
        feat_cols = [c for c in df.columns if c != "SMILES"]
        if feat_cols:
            df = df.with_columns(pl.col(feat_cols).fill_null(0).cast(pl.Int32))
            if self.min_df > 1:
                dfreq = df.select([(pl.col(c) != 0).sum().alias(c)
                                   for c in feat_cols]).row(0)
                feat_cols = [c for c, n in zip(feat_cols, dfreq) if n >= self.min_df]
        return df.select(["SMILES", *sorted(feat_cols)])
