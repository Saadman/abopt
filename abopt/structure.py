"""Geometric features from a complex structure.

Why we need coordinates at all
------------------------------
The language model in `plm.py` reads one chain of sequence. It cannot know
which residues actually touch the antigen, because it never sees the antigen.
But "does this residue touch the target" is the single most important thing to
know about a mutation in a binding campaign: changing a residue buried in the
interface is a different act from changing one pointing out into solvent four
loops away.

That information is geometric, so it has to come from a structure. Here we
take it from the crystal structure of the complex. In a live campaign you
would usually not have one, and would substitute a predicted model -- which
is the point at which the quality of the prediction becomes a dominant risk,
and why `docs/` treats model confidence as a stage gate rather than a detail.

What we compute, per residue
----------------------------
- `min_dist_partner`: closest heavy-atom approach to the partner side of the
  complex. The direct measure of interface involvement.
- `contacts_partner`: partner heavy atoms within 5 A. Distinguishes a residue
  brushing the interface from one buried in its core.
- `neighbour_count`: own-side heavy atoms within 10 A of the side-chain
  centroid. A burial proxy: a residue with many neighbours is packed into the
  protein's interior, where mutations destabilise folding rather than alter
  binding.
- `sidechain_centroid_depth`: distance from the residue centroid to the
  centroid of its own chain. Crude, but it separates surface from core without
  needing a solvent-accessibility implementation.

Deliberately not implemented here
---------------------------------
Proper relative solvent accessibility (Shrake-Rupley or DSSP) and real
interface energetics (FoldX, Rosetta ddG, free-energy perturbation). Those are
the right tools and they are what you would use in a funded campaign. The
proxies above are chosen so that this pipeline has no compiled or licensed
dependencies and therefore actually runs anywhere -- a tradeoff recorded
rather than hidden, and the first thing to replace if these features turn out
to carry weight in the model.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .numbering import THREE_TO_ONE

# Backbone atoms, used to separate side-chain geometry from backbone geometry.
BACKBONE = {"N", "CA", "C", "O", "OXT"}


@dataclass
class Residue:
    chain: str
    number: int
    insertion: str
    aa: str
    atoms: List[Tuple[str, float, float, float]] = field(default_factory=list)

    @property
    def key(self) -> Tuple[str, int, str]:
        return (self.chain, self.number, self.insertion)

    def coords(self, sidechain_only: bool = False):
        if sidechain_only:
            picked = [a for a in self.atoms if a[0] not in BACKBONE]
            if picked:
                return [(x, y, z) for _, x, y, z in picked]
        return [(x, y, z) for _, x, y, z in self.atoms]

    def centroid(self, sidechain_only: bool = True) -> Tuple[float, float, float]:
        pts = self.coords(sidechain_only=sidechain_only)
        n = len(pts)
        return (
            sum(p[0] for p in pts) / n,
            sum(p[1] for p in pts) / n,
            sum(p[2] for p in pts) / n,
        )


def _dist2(a: Sequence[float], b: Sequence[float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


@dataclass
class Complex:
    """All residues of a structure, grouped by chain, with coordinates."""

    residues: List[Residue]
    by_chain: Dict[str, List[Residue]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.by_chain:
            for r in self.residues:
                self.by_chain.setdefault(r.chain, []).append(r)

    def chain_sequence(self, chain: str) -> str:
        return "".join(r.aa for r in self.by_chain.get(chain, []))

    def atoms_of(self, chains: Iterable[str]) -> List[Tuple[float, float, float]]:
        pts: List[Tuple[float, float, float]] = []
        for chain in chains:
            for r in self.by_chain.get(chain, []):
                pts.extend(r.coords())
        return pts


def load_complex(path: str | pathlib.Path) -> Complex:
    """Parse ATOM records into residues with coordinates.

    Only the first altloc of each atom is kept, and only the first model of a
    multi-model file, so that NMR ensembles do not silently multiply every
    residue and corrupt the neighbour counts.
    """
    residues: List[Residue] = []
    index: Dict[Tuple[str, int, str], Residue] = {}
    closed: set = set()

    with open(path, "r", errors="replace") as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if line.startswith("TER"):
                chain_id = line[21:22].strip()
                if chain_id:
                    closed.add(chain_id)
                continue
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue

            resname = line[17:20].strip()
            if resname not in THREE_TO_ONE:
                continue
            element = line[76:78].strip().upper()
            atom_name = line[12:16].strip()
            if element == "H" or atom_name.startswith("H"):
                continue  # heavy atoms only; hydrogens are usually absent anyway
            altloc = line[16:17].strip()
            if altloc not in ("", "A"):
                continue

            chain_id = line[21:22].strip() or "_"
            if chain_id in closed:
                continue
            try:
                number = int(line[22:26])
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            insertion = line[26:27].strip().upper()

            key = (chain_id, number, insertion)
            residue = index.get(key)
            if residue is None:
                residue = Residue(chain_id, number, insertion, THREE_TO_ONE[resname])
                index[key] = residue
                residues.append(residue)
            residue.atoms.append((atom_name, x, y, z))

    return Complex(residues=[r for r in residues if r.atoms])


@dataclass
class GeometryFeatures:
    min_dist_partner: float
    contacts_partner: int
    neighbour_count: int
    centroid_depth: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "min_dist_partner": self.min_dist_partner,
            "contacts_partner": float(self.contacts_partner),
            "neighbour_count": float(self.neighbour_count),
            "centroid_depth": self.centroid_depth,
        }


# A residue more than this far from the partner cannot be contributing directly
# to binding; the cap keeps the feature from being dominated by irrelevant
# distances on the far side of the molecule.
MAX_DIST = 30.0
CONTACT_CUTOFF = 5.0
NEIGHBOUR_CUTOFF = 10.0


def geometry_for_chain(
    cx: Complex,
    chain: str,
    partner_chains: Sequence[str],
) -> Dict[int, GeometryFeatures]:
    """Geometry features for every residue of `chain`, indexed by position.

    The index is the residue's 0-based offset within that chain's *observed*
    sequence, which is what `numbering.ChainResolver` also works in, so the two
    line up without further translation.
    """
    own = cx.by_chain.get(chain, [])
    partner_pts = cx.atoms_of(partner_chains)
    own_pts = cx.atoms_of([chain])

    contact2 = CONTACT_CUTOFF**2
    neighbour2 = NEIGHBOUR_CUTOFF**2

    chain_centroid = None
    if own_pts:
        chain_centroid = (
            sum(p[0] for p in own_pts) / len(own_pts),
            sum(p[1] for p in own_pts) / len(own_pts),
            sum(p[2] for p in own_pts) / len(own_pts),
        )

    out: Dict[int, GeometryFeatures] = {}
    for i, residue in enumerate(own):
        pts = residue.coords()

        best2 = float("inf")
        contacts = 0
        for p in pts:
            for q in partner_pts:
                d2 = _dist2(p, q)
                if d2 < best2:
                    best2 = d2
                if d2 <= contact2:
                    contacts += 1

        centroid = residue.centroid(sidechain_only=True)
        neighbours = sum(1 for q in own_pts if _dist2(centroid, q) <= neighbour2)

        depth = 0.0
        if chain_centroid is not None:
            depth = math.sqrt(_dist2(centroid, chain_centroid))

        out[i] = GeometryFeatures(
            min_dist_partner=min(math.sqrt(best2) if best2 < float("inf") else MAX_DIST, MAX_DIST),
            contacts_partner=contacts,
            neighbour_count=neighbours,
            centroid_depth=depth,
        )
    return out
