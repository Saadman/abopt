"""Developability liabilities: the reasons a tight binder still fails.

Why a separate module from affinity
-----------------------------------
A campaign that optimises only for binding produces molecules that bind
beautifully and cannot be made into a drug. The failures arrive late and are
expensive: the molecule aggregates at the 150 mg/mL needed for a subcutaneous
injection, or it loses 20% of its potency over two years on a shelf, or it
picks up a sugar chain in CHO cells that blocks its own binding site, or it
comes back from a clinical batch as a heterogeneous mixture that regulators
will not accept.

All of these are predictable from sequence, cheaply, before anything is made.
The checks below are mostly motif searches -- they cost microseconds and they
catch problems that otherwise surface in month fourteen. This is the highest
return-on-effort computation in the entire pipeline, and it is the part people
most often skip because it is not glamorous.

Position matters as much as presence
------------------------------------
A methionine in the framework is unremarkable. The same methionine in CDR-H3
is a potency-loss risk, because oxidising it changes the shape of the surface
that touches the antigen. So every liability below is reported with the region
it falls in, and the scoring weights CDR hits far more heavily than framework
hits.

A deliberate limitation, stated here rather than buried
-------------------------------------------------------
These are sequence motifs, not predictions of rate. `NG` is a *site* at which
deamidation can occur; whether it actually does, and how fast, depends on
local structure, solvent exposure, backbone flexibility and formulation pH.
Structure-aware tools and accelerated stability studies are what settle it.
Treating a motif count as a measured degradation rate would be overclaiming,
and the campaign should carry these as flags that trigger an assay, not as
verdicts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

# Kyte-Doolittle hydropathy. Positive is hydrophobic. Used for the surface
# patch proxy below.
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# pKa values for net-charge estimation (Bjellqvist-style side chain values).
_PKA_POS = {"K": 10.0, "R": 12.0, "H": 6.0}
_PKA_NEG = {"D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
_PKA_NTERM, _PKA_CTERM = 7.5, 3.55


@dataclass(frozen=True)
class Liability:
    """One flagged site."""

    kind: str
    chain: str
    index: int  # 0-based, start of the motif
    motif: str
    region: str
    severity: float  # 0-1, before region weighting
    note: str

    @property
    def label(self) -> str:
        return f"{self.chain}:{self.motif}{self.index + 1}"


# --------------------------------------------------------------------------
# Individual motif scans
# --------------------------------------------------------------------------
# N-linked glycosylation sequon. An N-X-S/T where X is not proline will be
# recognised by the glycosylation machinery in CHO cells and may acquire a
# branched sugar chain. In a CDR this can sterically block binding outright,
# and it always creates heterogeneity, because occupancy is partial -- you
# ship a mixture of glycosylated and unglycosylated molecule.
_GLYCOSYLATION = re.compile(r"N[^P][ST]")

# Asparagine deamidation: N loses its amide and becomes aspartate or
# isoaspartate, changing a neutral residue into a negative one. The following
# residue controls the rate; glycine is the worst because it is small and
# flexible enough to let the backbone attack the side chain.
_DEAMIDATION = {
    "NG": (1.0, "fastest deamidation motif; N->D/isoD, introduces a charge"),
    "NS": (0.6, "moderate deamidation risk"),
    "NN": (0.5, "moderate deamidation risk"),
    "NT": (0.4, "slower deamidation risk"),
    "NH": (0.3, "slow deamidation risk"),
}

# Aspartate isomerisation: D rearranges to isoaspartate via a succinimide,
# inserting an extra backbone carbon. In a CDR that is a shape change.
_ISOMERISATION = {
    "DG": (0.9, "aspartate isomerisation to isoAsp; backbone shape change"),
    "DS": (0.5, "moderate isomerisation risk"),
    "DD": (0.4, "moderate isomerisation risk"),
    "DT": (0.3, "slower isomerisation risk"),
}

# Acid-catalysed backbone cleavage. Fragmentation shows up as clipped species
# on a purity gel and counts against release specifications.
_FRAGMENTATION = {"DP": (0.6, "acid-labile Asp-Pro bond; fragmentation risk")}


def _scan_dipeptides(
    seq: str, chain: str, table: Dict[str, Tuple[float, str]], kind: str, region_of
) -> List[Liability]:
    out: List[Liability] = []
    for i in range(len(seq) - 1):
        pair = seq[i : i + 2]
        if pair in table:
            severity, note = table[pair]
            out.append(
                Liability(kind, chain, i, pair, region_of(chain, i), severity, note)
            )
    return out


def scan_chain(seq: str, chain: str, region_of) -> List[Liability]:
    """All sequence liabilities in one chain.

    `region_of(chain, index) -> str` supplies the CDR/FR context, injected so
    this module does not need to know how annotation works.
    """
    found: List[Liability] = []

    for m in _GLYCOSYLATION.finditer(seq):
        found.append(
            Liability(
                "glycosylation",
                chain,
                m.start(),
                m.group(),
                region_of(chain, m.start()),
                1.0,
                "N-linked glycosylation sequon (N-X-S/T); heterogeneity, and "
                "steric blocking if it sits in a CDR",
            )
        )

    found += _scan_dipeptides(seq, chain, _DEAMIDATION, "deamidation", region_of)
    found += _scan_dipeptides(seq, chain, _ISOMERISATION, "isomerisation", region_of)
    found += _scan_dipeptides(seq, chain, _FRAGMENTATION, "fragmentation", region_of)

    for i, aa in enumerate(seq):
        if aa == "M":
            found.append(
                Liability(
                    "oxidation", chain, i, "M", region_of(chain, i), 0.7,
                    "methionine oxidation; potency loss on storage if in a CDR",
                )
            )
        elif aa == "W":
            found.append(
                Liability(
                    "oxidation", chain, i, "W", region_of(chain, i), 0.6,
                    "tryptophan oxidation; also a photodegradation and "
                    "aggregation risk",
                )
            )

    # Cysteines should come in disulfide pairs. A variable domain has one
    # canonical internal disulfide, so two cysteines is correct and an odd
    # count means a free thiol: it will scramble disulfides, dimerise the
    # molecule, or form mixed species with media components.
    cys = [i for i, aa in enumerate(seq) if aa == "C"]
    if len(cys) % 2 == 1:
        found.append(
            Liability(
                "free_cysteine", chain, cys[-1], "C", region_of(chain, cys[-1]), 1.0,
                f"odd cysteine count ({len(cys)}); unpaired thiol risks "
                "disulfide scrambling and covalent dimers",
            )
        )

    return found


# --------------------------------------------------------------------------
# Whole-molecule properties
# --------------------------------------------------------------------------
def net_charge(seq: str, ph: float = 7.4) -> float:
    """Net charge at a given pH, Henderson-Hasselbalch per ionisable group."""
    charge = 1.0 / (1.0 + 10 ** (ph - _PKA_NTERM))
    charge -= 1.0 / (1.0 + 10 ** (_PKA_CTERM - ph))
    for aa, pka in _PKA_POS.items():
        charge += seq.count(aa) / (1.0 + 10 ** (ph - pka))
    for aa, pka in _PKA_NEG.items():
        charge -= seq.count(aa) / (1.0 + 10 ** (pka - ph))
    return charge


def isoelectric_point(seq: str) -> float:
    """pH at which net charge is zero, by bisection.

    Worth tracking for two reasons. A pI close to the formulation pH means low
    net charge, so the molecules have little electrostatic reason to repel each
    other and are more likely to aggregate. And a high pI (above ~9) correlates
    with faster clearance and more off-target tissue binding in vivo, because a
    strongly basic surface sticks to the negatively charged cell membranes it
    drifts past.
    """
    lo, hi = 2.0, 12.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if net_charge(seq, mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def hydrophobic_patch_score(
    seq: str, positions: Iterable[int], window: int = 5
) -> float:
    """Largest mean hydropathy over any `window` of the given positions.

    A crude stand-in for what you actually want, which is the area of the
    largest contiguous hydrophobic patch on the solvent-exposed surface of a
    folded structure. That needs coordinates, so it belongs to the structural
    stage. This sequence-only version is still useful as an early filter,
    because a run of five hydrophobic residues inside a CDR is a bad sign
    regardless of how it folds -- exposed hydrophobic surface is how molecules
    find each other and aggregate.
    """
    idx = sorted(set(positions))
    if len(idx) < window:
        return 0.0
    best = -10.0
    for s in range(len(idx) - window + 1):
        block = idx[s : s + window]
        if block[-1] - block[0] != window - 1:  # require contiguity
            continue
        best = max(best, sum(KYTE_DOOLITTLE[seq[i]] for i in block) / window)
    return max(best, 0.0)


# --------------------------------------------------------------------------
# Aggregate report
# --------------------------------------------------------------------------
# A liability in a binding loop is a different proposition from the same
# liability in the framework: the framework one is a stability and
# manufacturability concern, the CDR one also threatens potency.
REGION_WEIGHT = {"CDR-H3": 3.0, "CDR-H1": 2.0, "CDR-H2": 2.0,
                 "CDR-L1": 1.5, "CDR-L2": 1.5, "CDR-L3": 2.0, "FR": 0.5}


@dataclass
class LiabilityReport:
    liabilities: List[Liability] = field(default_factory=list)
    pi_vh: float = 0.0
    pi_vl: float = 0.0
    patch_h: float = 0.0
    patch_l: float = 0.0

    @property
    def weighted_burden(self) -> float:
        """Single scalar for ranking. Lower is better.

        Severity times region weight, summed. This is a heuristic and is
        treated as one -- it is used to break ties and to flag outliers, never
        as a substitute for the measured stability data that arrives later.
        """
        return sum(
            liability.severity * REGION_WEIGHT.get(liability.region, 1.0)
            for liability in self.liabilities
        )

    def in_cdrs(self) -> List[Liability]:
        return [l for l in self.liabilities if l.region != "FR"]

    def by_kind(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for liability in self.liabilities:
            counts[liability.kind] = counts.get(liability.kind, 0) + 1
        return dict(sorted(counts.items()))

    def table(self, cdr_only: bool = False) -> List[Tuple[str, str, str, str, float, str]]:
        rows = []
        source = self.in_cdrs() if cdr_only else self.liabilities
        for l in sorted(source, key=lambda x: (x.chain, x.index)):
            rows.append((l.chain, l.label, l.kind, l.region, l.severity, l.note))
        return rows


def assess(antibody, vh: Optional[str] = None, vl: Optional[str] = None) -> LiabilityReport:
    """Full liability report for an antibody or one of its variants.

    Pass `vh`/`vl` to assess a mutated sequence against the parent's CDR
    annotation. We deliberately reuse the parent's region boundaries rather
    than re-annotating: a point mutation does not move the loops, and
    re-running annotation on every one of thousands of variants would be both
    slow and a source of inconsistency if an anchor happened to be mutated.
    """
    vh = vh if vh is not None else antibody.vh
    vl = vl if vl is not None else antibody.vl
    region_of = antibody.region_of

    report = LiabilityReport(
        liabilities=scan_chain(vh, "H", region_of) + scan_chain(vl, "L", region_of),
        pi_vh=isoelectric_point(vh),
        pi_vl=isoelectric_point(vl),
    )

    h_cdr = [i for ch, i in antibody.designable_positions() if ch == "H"]
    l_cdr = [i for ch, i in antibody.designable_positions() if ch == "L"]
    report.patch_h = hydrophobic_patch_score(vh, h_cdr)
    report.patch_l = hydrophobic_patch_score(vl, l_cdr)
    return report
