"""Resolve literature mutation labels onto sequence indices.

The problem this solves
-----------------------
Public antibody mutation data is labelled in the numbering scheme of whatever
structure the authors worked from. AB-Bind writes a mutation as `H:Y100aA`,
meaning "on the heavy chain, the tyrosine at Kabat position 100a becomes
alanine". Our pipeline works on plain sequence strings, where that residue is
simply index 105.

Those two coordinate systems are not related by any arithmetic. Kabat inserts
extra positions into long loops with letter suffixes (100a, 100b, 100c) so
that equivalent residues in different antibodies share a number. The whole
point of the scheme is that it is *not* a linear index.

So the mapping has to come from the structure file, which carries both: PDB
records store the author's residue number and insertion code alongside the
residue identity and in sequence order. We read the chain in order, build the
label -> index map, then align that chain onto our own sequence.

Two things bit us while writing this, both worth keeping in mind as general
data-curation hazards rather than quirks of one dataset:

1. PDB files write insertion codes in upper case (`100A`); AB-Bind writes them
   in lower case (`Y100a`). A case-sensitive lookup silently drops every
   inserted residue -- and inserted residues are concentrated in CDR-H3, which
   is the most important loop. The rows you lose are the rows you least want
   to lose.
2. Crystal structures have unresolved residues. The observed sequence can have
   gaps relative to the construct, so "index into the observed chain" is not
   the same as "index into the reference sequence". We align rather than assume.

Every resolution is checked against the wildtype residue named in the label.
A mismatch raises instead of guessing: a mis-mapped label becomes a training
example whose features describe one residue and whose target describes
another, which is worse than having no example at all.
"""

from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # Common modified residues, mapped to their parent so they do not
    # silently truncate a chain.
    "MSE": "M", "HYP": "P", "SEP": "S", "TPO": "T", "PCA": "Q", "CSO": "C",
}

# e.g. "H:Y100aA" -> chain H, wt Y, number 100, insertion a, mut A
_LABEL = re.compile(r"^(?P<chain>[A-Za-z0-9]+):(?P<wt>[A-Z])(?P<num>-?\d+)(?P<ins>[A-Za-z]?)(?P<mut>[A-Z])$")


class NumberingError(ValueError):
    """Raised when a label cannot be resolved onto a sequence."""


@dataclass(frozen=True)
class ParsedLabel:
    chain: str
    wt: str
    number: int
    insertion: str
    mut: str

    @property
    def key(self) -> Tuple[int, str]:
        """Residue key, with the insertion code upper-cased to match the PDB."""
        return (self.number, self.insertion.upper())

    def __str__(self) -> str:
        return f"{self.chain}:{self.wt}{self.number}{self.insertion}{self.mut}"


def parse_label(label: str) -> ParsedLabel:
    m = _LABEL.match(label.strip())
    if m is None:
        raise NumberingError(f"cannot parse mutation label {label!r}")
    return ParsedLabel(
        chain=m.group("chain").upper(),
        wt=m.group("wt"),
        number=int(m.group("num")),
        insertion=m.group("ins"),
        mut=m.group("mut"),
    )


@dataclass
class StructureChain:
    """One chain of a PDB file, in deposition order."""

    chain_id: str
    residues: List[Tuple[int, str, str]]  # (number, insertion_upper, one_letter)

    @property
    def sequence(self) -> str:
        return "".join(aa for _, _, aa in self.residues)

    def index_of(self, number: int, insertion: str = "") -> Optional[int]:
        target = (number, insertion.upper())
        for i, (num, ins, _) in enumerate(self.residues):
            if (num, ins) == target:
                return i
        return None


def parse_pdb_chains(path: str | pathlib.Path) -> Dict[str, StructureChain]:
    """Read ATOM records into ordered per-chain residue lists.

    We walk ATOM records rather than SEQRES because the author numbering we
    need lives on the ATOM records. Only the first altloc of each residue is
    kept, and we stop a chain at the first TER so that a second copy of the
    same chain id in a multi-assembly file does not get concatenated on.
    """
    chains: Dict[str, StructureChain] = {}
    seen: Dict[str, set] = {}
    closed: set = set()

    with open(path, "r", errors="replace") as handle:
        for line in handle:
            record = line[:6]
            if record == "TER   " or record.startswith("TER"):
                chain_id = line[21:22].strip()
                if chain_id:
                    closed.add(chain_id)
                continue
            if record not in ("ATOM  ", "HETATM"):
                continue
            resname = line[17:20].strip()
            if resname not in THREE_TO_ONE:
                continue
            chain_id = line[21:22].strip() or "_"
            if chain_id in closed:
                continue
            try:
                number = int(line[22:26])
            except ValueError:
                continue
            insertion = line[26:27].strip().upper()

            key = (number, insertion)
            bucket = seen.setdefault(chain_id, set())
            if key in bucket:
                continue
            bucket.add(key)
            chains.setdefault(chain_id, StructureChain(chain_id, [])).residues.append(
                (number, insertion, THREE_TO_ONE[resname])
            )

    return chains


def align_offset(reference: str, observed: str) -> Optional[int]:
    """Offset such that observed[i] corresponds to reference[i + offset].

    Crystal structures lose residues at termini and in disordered loops, so
    the observed chain is usually a ragged subsequence of the construct. We
    first try an exact substring match, which covers the clean case, then fall
    back to the offset that maximises identity. Returning None when nothing
    reaches a sane identity threshold is deliberate -- a forced alignment is
    how a whole chain's labels end up shifted by one.
    """
    if not observed or not reference:
        return None

    exact = reference.find(observed)
    if exact >= 0:
        return exact

    best_offset, best_score = None, 0.0
    lo = -len(observed) + 10
    hi = len(reference) - 10
    for offset in range(lo, hi + 1):
        matches = total = 0
        for i, aa in enumerate(observed):
            j = i + offset
            if 0 <= j < len(reference):
                total += 1
                matches += reference[j] == aa
        if total >= 30:
            score = matches / total
            if score > best_score:
                best_offset, best_score = offset, score

    return best_offset if best_score >= 0.85 else None


@dataclass
class ChainResolver:
    """Maps (number, insertion) labels onto indices of a reference sequence."""

    chain_id: str
    reference: str
    structure: StructureChain
    offset: int

    def resolve(self, number: int, insertion: str = "") -> Optional[int]:
        observed_index = self.structure.index_of(number, insertion)
        if observed_index is None:
            return None
        ref_index = observed_index + self.offset
        if not 0 <= ref_index < len(self.reference):
            return None
        return ref_index


def build_resolvers(
    pdb_path: str | pathlib.Path,
    references: Dict[str, str],
) -> Dict[str, ChainResolver]:
    """Build one resolver per chain we have a reference sequence for.

    `references` maps chain id -> the sequence our pipeline works on, e.g.
    {"H": antibody.vh, "L": antibody.vl}.
    """
    chains = parse_pdb_chains(pdb_path)
    resolvers: Dict[str, ChainResolver] = {}
    for chain_id, reference in references.items():
        structure = chains.get(chain_id)
        if structure is None:
            continue
        offset = align_offset(reference, structure.sequence)
        if offset is None:
            continue
        resolvers[chain_id] = ChainResolver(
            chain_id=chain_id,
            reference=reference,
            structure=structure,
            offset=offset,
        )
    return resolvers


def resolve_label(
    label: str, resolvers: Dict[str, ChainResolver]
) -> Tuple[str, int, str, str]:
    """Resolve one label to (chain, index, wt, mut), validating the wildtype."""
    parsed = parse_label(label)
    resolver = resolvers.get(parsed.chain)
    if resolver is None:
        raise NumberingError(f"{parsed}: no resolver for chain {parsed.chain}")

    index = resolver.resolve(parsed.number, parsed.insertion)
    if index is None:
        raise NumberingError(
            f"{parsed}: position {parsed.number}{parsed.insertion} not observed "
            f"in chain {parsed.chain}"
        )

    found = resolver.reference[index]
    if found != parsed.wt:
        raise NumberingError(
            f"{parsed}: label says wildtype {parsed.wt} but reference has "
            f"{found} at index {index}"
        )
    return parsed.chain, index, parsed.wt, parsed.mut
