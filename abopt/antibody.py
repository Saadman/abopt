"""The Antibody object: paired variable domains plus their annotated loops.

A therapeutic IgG is large (~150 kDa, four chains), but essentially all of the
binding is done by two small domains: VH on the heavy chain and VL on the
light chain. Together they form the Fv, and the six CDR loops sit at its tip.
Engineering campaigns therefore work on VH and VL and leave the rest of the
molecule alone -- the constant regions are chosen for effector function and
half-life, not for binding, and mutating them is a different project.

So this class holds exactly two sequences, their CDR annotations, and a
`Variant` representation for the mutated designs the pipeline produces.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .anatomy import AMINO_ACIDS, ChainAnatomy, annotate_chain


@dataclass(frozen=True)
class Mutation:
    """One substitution, addressed by chain and 0-based sequence index.

    We store the wildtype residue explicitly even though it is recoverable
    from the parent sequence. It makes the object self-describing in logs, and
    it lets us assert on application that we are mutating what we think we
    are. That assertion is cheap and it catches the whole class of off-by-one
    frame errors that are otherwise invisible: a mutation applied one residue
    out still produces a valid-looking sequence.
    """

    chain: str  # "H" or "L"
    index: int  # 0-based into that chain's sequence
    wt: str
    mut: str

    def __str__(self) -> str:
        """Label in *sequence* numbering, 1-based.

        The `s` suffix is not decoration. Antibody positions are quoted in at
        least four schemes, and the literature uses Kabat while our arrays use
        sequence offsets. During development this pipeline produced a design
        called "H:P53S" that an antibody engineer would read as Kabat position
        53 -- which in trastuzumab is a threonine, not a proline. The actual
        residue was Kabat H:P52a. Same molecule, same atom, two coordinate
        systems, and a label that silently meant the wrong thing.

        So every label states its scheme. `Antibody.author_label` renders the
        same mutation in the structure's own numbering when a structure is
        available, and `campaign` reports both side by side.
        """
        return f"{self.chain}:{self.wt}{self.index + 1}{self.mut}s"

    @property
    def label(self) -> str:
        return str(self)

    @property
    def seq_index(self) -> int:
        return self.index


@dataclass
class Antibody:
    """A scaffold antibody: the starting point of the campaign."""

    name: str
    vh: str
    vl: str
    antigen: Optional[str] = None
    notes: str = ""
    anatomy: Dict[str, ChainAnatomy] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.vh = self.vh.strip().upper().replace(" ", "")
        self.vl = self.vl.strip().upper().replace(" ", "")
        if not self.anatomy:
            self.anatomy = {
                "H": annotate_chain(self.vh, "H"),
                "L": annotate_chain(self.vl, "L"),
            }

    # -- access -----------------------------------------------------------
    def sequence(self, chain: str) -> str:
        return self.vh if chain.upper() == "H" else self.vl

    def cdr_table(self) -> List[Tuple[str, str, int, int, str]]:
        """(chain, cdr, start_1based, end_1based, sequence) for all six loops."""
        rows = []
        for chain in ("H", "L"):
            anat = self.anatomy[chain]
            for name, lo, hi, seq in anat.summary():
                rows.append((chain, name, lo, hi, seq))
        return rows

    def designable_positions(
        self, loops: Optional[Iterable[str]] = None
    ) -> List[Tuple[str, int]]:
        """Positions the campaign is allowed to mutate.

        Defaults to all six CDRs. Restricting to CDRs is not a technicality:
        framework mutations are far more likely to break folding or expression,
        and they raise immunogenicity risk by moving the molecule away from the
        human germline it was humanised onto. The framework is load-bearing.
        """
        wanted = set(loops) if loops else None
        out: List[Tuple[str, int]] = []
        for chain in ("H", "L"):
            anat = self.anatomy[chain]
            for name, region in sorted(anat.cdrs.items()):
                if wanted and name not in wanted:
                    continue
                out.extend((chain, i) for i in region.positions())
        return out

    def region_of(self, chain: str, index: int) -> str:
        return self.anatomy[chain.upper()].region_of(index)

    # -- numbering --------------------------------------------------------
    def attach_numbering(self, numbering: Dict[str, List[Tuple[int, str]]]) -> None:
        """Record the structure's author numbering, per chain, in sequence order.

        `numbering[chain][i]` is the (number, insertion) the depositor gave to
        the residue at sequence index `i`. Supplied by `campaign` from the
        structure it has already parsed, so reports can quote the scheme the
        literature and the wet lab actually use.
        """
        self._numbering = numbering

    def author_label(self, mutation: "Mutation") -> Optional[str]:
        """The same mutation in the structure's numbering, e.g. "H:P52aA"."""
        numbering = getattr(self, "_numbering", None)
        if not numbering:
            return None
        chain = numbering.get(mutation.chain)
        if not chain or mutation.index >= len(chain):
            return None
        number, insertion = chain[mutation.index]
        return (
            f"{mutation.chain}:{mutation.wt}{number}{insertion.lower()}{mutation.mut}"
        )

    # -- variants ---------------------------------------------------------
    def apply(self, mutations: Iterable[Mutation]) -> Tuple[str, str]:
        """Return (vh, vl) with the mutations applied.

        Asserts each wildtype matches before substituting. An index error here
        would otherwise propagate into every score downstream as a plausible
        number, which is the failure mode that is hardest to notice.
        """
        chains = {"H": list(self.vh), "L": list(self.vl)}
        for m in mutations:
            seq = chains[m.chain]
            if seq[m.index] != m.wt:
                raise ValueError(
                    f"{m}: expected {m.wt} at {m.chain} index {m.index}, "
                    f"found {seq[m.index]}"
                )
            if m.mut not in AMINO_ACIDS:
                raise ValueError(f"{m}: {m.mut} is not a standard amino acid")
            seq[m.index] = m.mut
        return "".join(chains["H"]), "".join(chains["L"])

    # -- io ---------------------------------------------------------------
    @classmethod
    def from_json(cls, path: str | pathlib.Path) -> "Antibody":
        payload = json.loads(pathlib.Path(path).read_text())
        return cls(
            name=payload["name"],
            vh=payload["vh"],
            vl=payload["vl"],
            antigen=payload.get("antigen"),
            notes=payload.get("notes", ""),
        )

    def to_fasta(self) -> str:
        return f">{self.name}|VH\n{self.vh}\n>{self.name}|VL\n{self.vl}\n"


@dataclass
class Variant:
    """A designed candidate: the scaffold plus a set of mutations."""

    parent: Antibody
    mutations: Tuple[Mutation, ...]
    scores: Dict[str, float] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return "WT" if not self.mutations else "+".join(m.label for m in self.mutations)

    @property
    def n_mut(self) -> int:
        return len(self.mutations)

    def sequences(self) -> Tuple[str, str]:
        return self.parent.apply(self.mutations)

    def touches(self) -> List[str]:
        """Which loops this variant modifies -- used for diversity gating."""
        return sorted({self.parent.region_of(m.chain, m.index) for m in self.mutations})
