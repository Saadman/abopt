"""Locate the CDR loops inside an antibody variable domain.

Why this module exists at all
-----------------------------
Everything downstream -- which positions we are allowed to mutate, which
liabilities actually matter, which residues we score with a protein language
model -- depends on knowing where the six binding loops are. Get this wrong by
one residue and every table in the pipeline is quietly, plausibly wrong.

An antibody's binding surface is six short loops, three on the heavy chain
(H1, H2, H3) and three on the light chain (L1, L2, L3). They are called
Complementarity Determining Regions: "complementarity" because their shape is
complementary to the antigen's. Between them sit four framework regions, which
are structurally conserved -- they hold the loops in place and barely vary
between antibodies. That conservation is what makes this module possible: we
find the loops by locating the *framework* landmarks around them.

Numbering schemes
-----------------
There is no single agreed definition of where a CDR starts and stops. Kabat
draws the boundaries from sequence variability, Chothia from structural
superposition, IMGT from germline gene alignment. They disagree, most visibly
at H1. We implement Kabat because the public mutational datasets we train on
(AB-Bind, SKEMPI) are annotated in Kabat/PDB numbering, and a mismatch between
the numbering in your labels and the numbering in your features is one of the
easier ways to silently poison a model.

If ANARCI is installed we defer to it, because a maintained HMM alignment
beats hand-written anchors on unusual sequences. The anchor-based fallback
below exists so the pipeline runs in a bare environment, which matters for
reproducibility: a demo that needs a conda-only dependency is a demo that
stops working.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

Chain = Literal["H", "L"]

# The 20 standard amino acids, in the order the rest of the package uses for
# every L x 20 matrix. Kept identical to DeepMutate-3D's AMINO_ACIDS so the
# language-model code can be shared without a reordering bug.
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class Region:
    """A named stretch of one chain, as half-open sequence indices."""

    name: str
    chain: str
    start: int  # 0-based, inclusive
    end: int  # 0-based, exclusive

    @property
    def length(self) -> int:
        return self.end - self.start

    def sequence(self, chain_seq: str) -> str:
        return chain_seq[self.start : self.end]

    def positions(self) -> List[int]:
        return list(range(self.start, self.end))


@dataclass
class ChainAnatomy:
    """Where the three CDRs sit in one variable domain."""

    chain: str
    sequence: str
    cdrs: Dict[str, Region] = field(default_factory=dict)
    scheme: str = "kabat"
    source: str = "anchor"  # "anarci" when ANARCI did the work

    def cdr_positions(self) -> List[int]:
        out: List[int] = []
        for region in self.cdrs.values():
            out.extend(region.positions())
        return sorted(out)

    def region_of(self, index: int) -> str:
        """Which region a sequence index falls in. Used for grouping tables."""
        for name, region in self.cdrs.items():
            if region.start <= index < region.end:
                return name
        return "FR"

    def summary(self) -> List[Tuple[str, int, int, str]]:
        rows = []
        for name, region in sorted(self.cdrs.items()):
            rows.append(
                (name, region.start + 1, region.end, region.sequence(self.sequence))
            )
        return rows


class AnnotationError(ValueError):
    """Raised when the framework landmarks cannot be found.

    Deliberately an error rather than a silent best guess. A wrong CDR
    boundary is worse than a crash because it keeps producing numbers.
    """


# --------------------------------------------------------------------------
# Framework landmarks
# --------------------------------------------------------------------------
# Heavy chain, Kabat:
#   Cys22 ... Trp36 bracket CDR-H1 (H1 = the five residues before Trp36)
#   CDR-H2 runs from Trp36+14 up to the conserved R[FLIV]T[IML][STA] of FR3
#   Cys92 ... the WGxG motif of FR4 bracket CDR-H3 (H3 starts at Cys92+3)
#
# Light chain, Kabat:
#   Cys23 ... Trp35 bracket CDR-L1 (L1 = everything strictly between them)
#   CDR-L2 is the seven residues starting Trp35+15
#   Cys88 ... the FGxG motif of FR4 bracket CDR-L3 (L3 starts at Cys88+1)
#
# These are the landmarks every numbering scheme agrees on, which is exactly
# why they are usable as anchors.

_FR3_HEAVY = re.compile(r"R[FLIVA]T[IMLVF][STAR]")
_FR4_HEAVY = re.compile(r"W[GA][QKRAETS]G")
_FR4_LIGHT = re.compile(r"F[GA][QAGSE]G")


def _first_cys(seq: str, lo: int, hi: int) -> int:
    idx = seq.find("C", lo, hi)
    if idx < 0:
        raise AnnotationError(
            f"no conserved cysteine found in positions {lo + 1}-{hi}; "
            "is this a variable domain?"
        )
    return idx


def _annotate_heavy(seq: str) -> Dict[str, Region]:
    # --- CDR-H1 -----------------------------------------------------------
    cys22 = _first_cys(seq, 15, 30)
    trp36 = seq.find("W", cys22 + 9)
    if trp36 < 0:
        raise AnnotationError("conserved Trp36 not found downstream of Cys22")
    if trp36 - cys22 < 10:
        raise AnnotationError("Cys22/Trp36 spacing too short to contain CDR-H1")
    h1 = Region("CDR-H1", "H", trp36 - 5, trp36)

    # --- CDR-H2 -----------------------------------------------------------
    # Framework 2 is the 13 residues after Trp36, so H2 opens at Trp36+14.
    h2_start = trp36 + 14
    fr3 = _FR3_HEAVY.search(seq, h2_start + 5)
    if fr3 is None:
        raise AnnotationError("framework-3 motif R[FLIVA]T[IMLVF][STAR] not found")
    h2 = Region("CDR-H2", "H", h2_start, fr3.start())

    # --- CDR-H3 -----------------------------------------------------------
    fr4 = _FR4_HEAVY.search(seq, fr3.end())
    if fr4 is None:
        raise AnnotationError("framework-4 WGxG motif not found")
    cys92 = seq.rfind("C", fr3.end(), fr4.start())
    if cys92 < 0:
        raise AnnotationError("conserved Cys92 not found before the WGxG motif")
    # Kabat places H3 at 95-102: Cys is 92, so positions 93 and 94 are skipped.
    h3 = Region("CDR-H3", "H", cys92 + 3, fr4.start())
    if h3.length < 1:
        raise AnnotationError("CDR-H3 resolved to zero length")

    return {"CDR-H1": h1, "CDR-H2": h2, "CDR-H3": h3}


def _annotate_light(seq: str) -> Dict[str, Region]:
    # --- CDR-L1 -----------------------------------------------------------
    cys23 = _first_cys(seq, 15, 30)
    trp35 = seq.find("W", cys23 + 8)
    if trp35 < 0:
        raise AnnotationError("conserved Trp35 not found downstream of Cys23")
    l1 = Region("CDR-L1", "L", cys23 + 1, trp35)

    # --- CDR-L2 -----------------------------------------------------------
    # Kabat L2 is a fixed seven residues, opening 15 after Trp35.
    l2 = Region("CDR-L2", "L", trp35 + 15, trp35 + 22)
    if l2.end > len(seq):
        raise AnnotationError("sequence too short to contain CDR-L2")

    # --- CDR-L3 -----------------------------------------------------------
    fr4 = _FR4_LIGHT.search(seq, l2.end)
    if fr4 is None:
        raise AnnotationError("framework-4 FGxG motif not found")
    cys88 = seq.rfind("C", l2.end, fr4.start())
    if cys88 < 0:
        raise AnnotationError("conserved Cys88 not found before the FGxG motif")
    l3 = Region("CDR-L3", "L", cys88 + 1, fr4.start())

    return {"CDR-L1": l1, "CDR-L2": l2, "CDR-L3": l3}


def _annotate_with_anarci(seq: str, chain: Chain) -> Optional[Dict[str, Region]]:
    """Use ANARCI when it is available. Returns None if it is not."""
    try:
        from anarci import run_anarci  # type: ignore
    except Exception:
        return None

    try:
        _, numbered, _, _ = run_anarci([("q", seq)], scheme="kabat")
        if not numbered or numbered[0] is None:
            return None
        alignment = numbered[0][0][0]
    except Exception:
        return None

    # Kabat CDR definitions as (first, last) inclusive numbered positions.
    bounds = (
        {"CDR-H1": (31, 35), "CDR-H2": (50, 65), "CDR-H3": (95, 102)}
        if chain == "H"
        else {"CDR-L1": (24, 34), "CDR-L2": (50, 56), "CDR-L3": (89, 97)}
    )

    # ANARCI returns gaps as "-"; only real residues advance the sequence index.
    index_of: Dict[int, int] = {}
    cursor = 0
    for (number, _insertion), residue in alignment:
        if residue != "-":
            index_of.setdefault(number, cursor)
            cursor += 1

    regions: Dict[str, Region] = {}
    for name, (lo, hi) in bounds.items():
        present = [n for n in range(lo, hi + 1) if n in index_of]
        if not present:
            return None
        start = index_of[min(present)]
        end = index_of[max(present)] + 1
        regions[name] = Region(name, chain, start, end)
    return regions


def annotate_chain(sequence: str, chain: Chain) -> ChainAnatomy:
    """Find the three CDRs in one variable domain.

    Prefers ANARCI, falls back to framework anchors.
    """
    seq = sequence.strip().upper().replace(" ", "")
    unknown = sorted(set(seq) - set(AMINO_ACIDS))
    if unknown:
        raise AnnotationError(f"non-amino-acid characters: {', '.join(unknown)}")
    if len(seq) < 80:
        raise AnnotationError(
            f"sequence is {len(seq)} residues; a variable domain is ~110-130. "
            "Did you pass a CDR or a full-length chain by mistake?"
        )

    regions = _annotate_with_anarci(seq, chain)
    source = "anarci"
    if regions is None:
        regions = _annotate_heavy(seq) if chain == "H" else _annotate_light(seq)
        source = "anchor"

    return ChainAnatomy(chain=chain, sequence=seq, cdrs=regions, source=source)
