# References

Primary sources for the descriptors implemented in this package. Each entry
notes the paper's role and where it surfaces in
`src/sheridan_fingerprint/descriptors.py`.

| Paper | Role in this code |
|-------|-------------------|
| **Kearsley, Sallamack, Fluder, Andose, Mosley, Sheridan.** *Chemical Similarity Using Physiochemical Property Descriptors.* J. Chem. Inf. Comput. Sci. **1996**, 36, 118–127. | **The paper this package implements.** Defines all eight descriptor families (`ap/bp/hp/cp` + `tt/bt/ht/ct`), the overlapping 7-bucket scheme for charge/logP, the Carhart similarity index, and the A50 / enhancement merit measures. |
| **Bush, Sheridan.** *PATTY: A Programmable Atom Typer and Language for Automatic Classification of Atoms in Molecular Databases.* J. Chem. Inf. Comput. Sci. **1993**, 33, 756–762. | Source of the 7-class binding-property atom typing for `bp`/`bt` (`_BP_RULES`, `_bp_labels`). **Figure 2** is the rule set transcribed; **Figure 3** is the labelled structure set validated against. |
| **Klopman, Wang.** *A Computer Automated Structure Evaluation (CASE) Approach to Calculation of Partition Coefficient.* J. Comput. Chem. **1991**, 12, 1025–1032. | Source of the per-atom logP for `hp`/`ht` (`kw_logp`, `kw_atom_logp`, `_KW_FRAGMENTS`). **Eq. (2)** gives the regression coefficients; **Table I** the star-centred fragments. Validated against the paper's own published predicted logP values. |
| **Meylan, Howard.** *Atom/Fragment Contribution Method for Estimating Octanol–Water Partition Coefficients.* J. Pharm. Sci. **1995**, 84, 83–92. | **Evaluated, not used.** Considered as a logP source before Klopman–Wang; rejected because it is a different method (not the one Kearsley cite) and its published fragment table is only partial. |

## Used *through* RDKit

These define typing schemes the package relies on but does not re-implement —
RDKit provides them, and the output is verified against RDKit's native
fingerprints.

- **Carhart, Smith, Venkataraghavan (1985)** — atom pairs (`ap`). Element / #heavy-neighbour / #π-electron atom typing. The `ap` count vectors are proven equal to RDKit's `GetAtomPairFingerprint`.
- **Nilakantan, Bauman, Dixon, Venkataraghavan (1987)** — topological torsions (`tt`). Proven equal to RDKit's `GetTopologicalTorsionFingerprint`.
- **Gasteiger, Marsili (1980)** — iterative partial-charge method behind `cp`/`ct`, via RDKit's `ComputeGasteigerCharges`.
