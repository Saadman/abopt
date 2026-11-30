"""One mutation -> one feature vector.

26 features, all of them something a structural biologist would name if you
asked why a mutation might hurt binding. Chosen over a learned embedding for
three reasons: ~1,100 labels will not support a high-dimensional
representation; a prediction has to be explainable to whoever decides whether
to make the molecule ("removes 60 A^2 of buried contact" beats "dimension 412
was high"); and when it fails you can see which feature misled it.

Groups:

1. Substitution chemistry -- size, charge, hydrophobicity, flexibility,
   aromaticity deltas.
2. Evolutionary plausibility -- LLR and per-residue sensitivity from plm.py.
   Kept despite the negative affinity result in evaluate.py: they carry
   folding-stability signal, and the model can downweight them.
3. Interface geometry from structure.py. Expected to dominate; binding is a
   contact phenomenon.
4. Identity flags -- to-Ala, to-Gly, to-Pro. Property deltas miss what these
   specifically mean: Ala deletes a side chain, Gly adds backbone freedom,
   Pro constrains local geometry and drops an H-bond donor.

BLOSUM62 is in there as a compact "how often does evolution swap these two",
which is a different statement from any single physical property.

FEATURE_NAMES order is the model's input contract. Appending is safe;
reordering silently invalidates every saved surrogate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .anatomy import AMINO_ACIDS
from .liabilities import KYTE_DOOLITTLE

# Side-chain van der Waals volume, A^3 (Zamyatnin 1972).
VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}

# Formal side-chain charge at physiological pH.
CHARGE = {aa: 0.0 for aa in AMINO_ACIDS}
CHARGE.update({"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0})

# Is the side chain aromatic? Aromatic rings at interfaces do a lot of work --
# stacking, cation-pi, and a large flat buried surface per residue.
AROMATIC = {aa: 0.0 for aa in AMINO_ACIDS}
AROMATIC.update({"F": 1.0, "W": 1.0, "Y": 1.0, "H": 0.5})

# Side-chain hydrogen bond donors plus acceptors, counted crudely.
HBOND = {
    "A": 0, "R": 3, "N": 2, "D": 2, "C": 1, "Q": 2, "E": 2, "G": 0,
    "H": 2, "I": 0, "L": 0, "K": 1, "M": 0, "F": 0, "P": 0, "S": 1,
    "T": 1, "W": 1, "Y": 1, "V": 0,
}

# Backbone flexibility proxy: glycine is free, proline is locked.
FLEXIBILITY = {aa: 0.0 for aa in AMINO_ACIDS}
FLEXIBILITY.update({"G": 1.0, "P": -1.0})

_BLOSUM62_RAW = """
   A  R  N  D  C  Q  E  G  H  I  L  K  M  F  P  S  T  W  Y  V
A  4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
R -1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
N -2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
D -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
C  0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
E -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
G  0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
H -2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
L -1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
K -1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
M -1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
F -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
S  1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
T  0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
V  0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""


def _parse_blosum() -> Dict[str, Dict[str, float]]:
    lines = [l for l in _BLOSUM62_RAW.strip().splitlines() if l.strip()]
    header = lines[0].split()
    table: Dict[str, Dict[str, float]] = {}
    for line in lines[1:]:
        parts = line.split()
        row_aa, values = parts[0], [float(v) for v in parts[1:]]
        table[row_aa] = dict(zip(header, values))
    return table


BLOSUM62 = _parse_blosum()


# The order here IS the model's input contract. Changing it without retraining
# silently permutes the features; `surrogate.py` therefore stores this list
# alongside the fitted model and refuses to predict if it disagrees.
FEATURE_NAMES: List[str] = [
    "d_hydropathy",
    "d_volume",
    "d_charge",
    "abs_d_charge",
    "d_aromatic",
    "d_hbond",
    "d_flexibility",
    "blosum62",
    "wt_hydropathy",
    "wt_volume",
    "wt_aromatic",
    "plm_llr",
    "plm_sensitivity",
    "min_dist_partner",
    "contacts_partner",
    "log_contacts_partner",
    "neighbour_count",
    "centroid_depth",
    "is_interface",
    "to_alanine",
    "to_glycine",
    "to_proline",
    "from_glycine",
    "from_proline",
    "buries_charge",
    "removes_aromatic_at_interface",
]


@dataclass
class FeatureContext:
    """Everything needed to featurise a mutation at one position."""

    wt: str
    mut: str
    plm_llr: float
    plm_sensitivity: float
    min_dist_partner: float
    contacts_partner: float
    neighbour_count: float
    centroid_depth: float


def featurise(ctx: FeatureContext) -> List[float]:
    """Build the feature vector, in `FEATURE_NAMES` order."""
    wt, mut = ctx.wt, ctx.mut
    import math

    is_interface = 1.0 if ctx.min_dist_partner <= 5.0 else 0.0
    d_charge = CHARGE[mut] - CHARGE[wt]

    values = {
        "d_hydropathy": KYTE_DOOLITTLE[mut] - KYTE_DOOLITTLE[wt],
        "d_volume": VOLUME[mut] - VOLUME[wt],
        "d_charge": d_charge,
        "abs_d_charge": abs(d_charge),
        "d_aromatic": AROMATIC[mut] - AROMATIC[wt],
        "d_hbond": float(HBOND[mut] - HBOND[wt]),
        "d_flexibility": FLEXIBILITY[mut] - FLEXIBILITY[wt],
        "blosum62": BLOSUM62[wt][mut],
        "wt_hydropathy": KYTE_DOOLITTLE[wt],
        "wt_volume": VOLUME[wt],
        "wt_aromatic": AROMATIC[wt],
        "plm_llr": ctx.plm_llr,
        "plm_sensitivity": ctx.plm_sensitivity,
        "min_dist_partner": ctx.min_dist_partner,
        "contacts_partner": ctx.contacts_partner,
        "log_contacts_partner": math.log1p(max(ctx.contacts_partner, 0.0)),
        "neighbour_count": ctx.neighbour_count,
        "centroid_depth": ctx.centroid_depth,
        "is_interface": is_interface,
        "to_alanine": 1.0 if mut == "A" else 0.0,
        "to_glycine": 1.0 if mut == "G" else 0.0,
        "to_proline": 1.0 if mut == "P" else 0.0,
        "from_glycine": 1.0 if wt == "G" else 0.0,
        "from_proline": 1.0 if wt == "P" else 0.0,
        # Putting a charge into a packed interface is specifically bad: there
        # is no water there to pay the desolvation cost.
        "buries_charge": abs(d_charge) * is_interface,
        # Aromatics bury a lot of surface per residue, so losing one from the
        # interface is a large, specific loss that the volume delta understates.
        "removes_aromatic_at_interface": max(
            AROMATIC[wt] - AROMATIC[mut], 0.0
        ) * is_interface,
    }
    return [values[name] for name in FEATURE_NAMES]
