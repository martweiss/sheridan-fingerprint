"""sheridan_fingerprint -- Kearsley (1996) physicochemical topological descriptors.

A SMILES -> polars featurizer producing the eight count-based atom-pair /
topological-torsion fingerprint families from Kearsley et al. 1996. See the
``descriptors`` module for the implementation (its docstring carries the full
fidelity / limitations table) and ``references/`` for the primary literature.
"""
from .analysis import (
    analyze,
    density_report,
    density_summary,
    featurize,
    feature_growth,
    most_common,
    per_family_columns,
    per_family_density,
    to_matrix,
)
from .descriptors import (
    SheridanDescriptors,
    kw_atom_logp,
    kw_fragment_counts,
    kw_logp,
)

__version__ = "0.1.0"
__all__ = [
    "SheridanDescriptors",
    "kw_logp",
    "kw_atom_logp",
    "kw_fragment_counts",
    "featurize",
    "analyze",
    "density_report",
    "density_summary",
    "feature_growth",
    "per_family_columns",
    "per_family_density",
    "most_common",
    "to_matrix",
]
