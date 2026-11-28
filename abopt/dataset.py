"""Build a training table from AB-Bind.

The dataset
-----------
AB-Bind (Sirin et al., Protein Science 2016) collects 1,101 mutations in 32
antibody-antigen and protein-protein complexes, each with an experimentally
measured change in binding free energy and a corresponding crystal structure.
It is small, it is real, and every row is traceable to a published assay.

Sign convention, stated explicitly because getting it backwards inverts every
conclusion you draw: ddG = dG(mutant) - dG(wildtype), in kcal/mol, so

    ddG > 0  ->  the mutation WEAKENED binding
    ddG < 0  ->  the mutation IMPROVED binding

Several entries are capped at 8.0 kcal/mol, meaning "binding was abolished and
could not be quantified". Those are censored observations, not measurements of
exactly 8.0. We keep them (they are real information: the mutation killed
binding) but flag them, so that a reader of the metrics knows that squared
error against a censored value is not meaningful and that rank-based metrics
are the honest choice.

What this module does
---------------------
For each row: parse the mutation label, resolve it onto the right chain of the
right structure, pull the language-model score for that substitution, compute
the interface geometry, and emit a feature vector with its label and its
group.

The `group` column is the PDB id of the complex, and it is the most important
column in the file. Two mutations in the same complex share an antigen, an
interface, an assay and often a publication. Splitting them across train and
test leaks, and the size of that leak is measured in `evaluate.py` rather
than assumed.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES, FeatureContext, featurise
from .numbering import NumberingError, parse_label
from .plm import ScanResult, scan_sequence
from .structure import Complex, geometry_for_chain, load_complex

CENSOR_VALUE = 8.0


@dataclass
class BuildReport:
    """What happened during the build. Printed, and worth reading.

    A silent dataset builder is a liability: rows get dropped for mundane
    reasons (a residue not resolved in the crystal, a chain absent from the
    file) and if you never look at the counts you will not notice that a
    quarter of your data vanished.
    """

    rows_in: int = 0
    rows_out: int = 0
    skipped_multi: int = 0
    skipped_no_structure: int = 0
    skipped_unresolved: int = 0
    skipped_bad_label: int = 0
    reasons: Dict[str, int] = None

    def __post_init__(self) -> None:
        if self.reasons is None:
            self.reasons = {}

    def note(self, reason: str) -> None:
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def summary(self) -> str:
        lines = [
            f"rows in dataset file      : {self.rows_in}",
            f"rows written              : {self.rows_out}",
            f"  skipped, multi-mutant   : {self.skipped_multi}",
            f"  skipped, no structure   : {self.skipped_no_structure}",
            f"  skipped, label unparsed : {self.skipped_bad_label}",
            f"  skipped, unresolved pos : {self.skipped_unresolved}",
        ]
        if self.reasons:
            lines.append("  top reasons:")
            for reason, count in sorted(
                self.reasons.items(), key=lambda kv: -kv[1]
            )[:8]:
                lines.append(f"    {count:4d}  {reason}")
        return "\n".join(lines)


def parse_partners(spec: str) -> Tuple[List[str], List[str]]:
    """Split AB-Bind's `Partners(A_B)` field, e.g. "C_HL" -> (["C"], ["H","L"]).

    The two sides are the two halves of the complex whose interaction energy
    was measured. Which side a mutated chain is on determines what counts as
    its "partner" for the geometry features.
    """
    left, _, right = spec.strip().partition("_")
    return list(left), list(right)


def partner_chains_for(chain: str, spec: str) -> Optional[List[str]]:
    a, b = parse_partners(spec)
    if chain in a:
        return b
    if chain in b:
        return a
    return None


def _structure_path(root: pathlib.Path, pdb: str) -> Optional[pathlib.Path]:
    """Prefer the crystal structure, fall back to the homology model.

    AB-Bind ships `HM_` homology models for complexes with no experimental
    structure of the exact construct. Using them is a real choice with a real
    cost: the geometry features become predictions rather than observations.
    We record which source was used in a `structure_source` column so that the
    effect can be measured instead of argued about.
    """
    direct = root / f"{pdb}.pdb"
    if direct.exists():
        return direct
    homology = root / f"HM_{pdb}.pdb"
    if homology.exists():
        return homology
    return None


def build(
    csv_path: str | pathlib.Path,
    structure_dir: str | pathlib.Path,
    plm_model: str = "650M",
    plm_mode: str = "wildtype",
    cache_dir: Optional[str | pathlib.Path] = ".cache",
    singles_only: bool = True,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, BuildReport]:
    """Assemble the feature table.

    `plm_mode` defaults to "wildtype" rather than "masked" here. Masked
    marginals cost one forward pass per residue, and this build scans every
    chain of 32 complexes including antigens of 500+ residues. Wildtype
    marginals cost one pass per window. DeepMutate-3D's ProteinGym benchmark
    found 650M wildtype-marginals (rho 0.431) beat 150M masked-marginals
    (rho 0.399), so spending the compute on model size rather than on scoring
    protocol is the better trade -- a conclusion carried over from that
    project rather than re-derived here.
    """
    root = pathlib.Path(structure_dir)
    df = pd.read_csv(csv_path, encoding="latin-1")
    report = BuildReport(rows_in=len(df))

    # Cache per-chain scans and geometry: many mutations share a chain, and
    # rescanning per row would multiply the cost by ~30x for no benefit.
    scans: Dict[Tuple[str, str], ScanResult] = {}
    geometry: Dict[Tuple[str, str], Dict[int, object]] = {}
    complexes: Dict[str, Complex] = {}

    records: List[Dict] = []

    for _, row in df.iterrows():
        pdb = str(row["#PDB"]).strip()
        mutation_field = str(row["Mutation"]).strip()
        partners = str(row["Partners(A_B)"]).strip()

        labels = [m.strip() for m in mutation_field.split(",") if m.strip()]
        if singles_only and len(labels) != 1:
            report.skipped_multi += 1
            continue

        path = _structure_path(root, pdb)
        if path is None:
            report.skipped_no_structure += 1
            report.note(f"{pdb}: no structure file")
            continue

        if pdb not in complexes:
            complexes[pdb] = load_complex(path)
        cx = complexes[pdb]

        try:
            parsed = [parse_label(l) for l in labels]
        except NumberingError as exc:
            report.skipped_bad_label += 1
            report.note(str(exc))
            continue

        p = parsed[0]
        chain = p.chain
        own = cx.by_chain.get(chain)
        if not own:
            report.skipped_unresolved += 1
            report.note(f"{pdb}: chain {chain} absent from structure")
            continue

        # Locate the residue by author numbering within the observed chain.
        index = None
        for i, residue in enumerate(own):
            if (residue.number, residue.insertion) == p.key:
                index = i
                break
        if index is None:
            report.skipped_unresolved += 1
            report.note(f"{pdb}: {p} position not observed")
            continue

        observed = cx.chain_sequence(chain)
        if observed[index] != p.wt:
            report.skipped_unresolved += 1
            report.note(
                f"{pdb}: {p} wildtype mismatch (structure has {observed[index]})"
            )
            continue

        partner = partner_chains_for(chain, partners)
        if partner is None:
            report.skipped_unresolved += 1
            report.note(f"{pdb}: chain {chain} not in partner spec {partners}")
            continue

        key = (pdb, chain)
        if key not in scans:
            scans[key] = scan_sequence(
                observed, model=plm_model, mode=plm_mode, cache_dir=cache_dir
            )
        if key not in geometry:
            geometry[key] = geometry_for_chain(cx, chain, partner)

        scan = scans[key]
        geom = geometry[key].get(index)
        if geom is None:
            report.skipped_unresolved += 1
            report.note(f"{pdb}: {p} geometry unavailable")
            continue

        ddg = float(row["ddG(kcal/mol)"])
        ctx = FeatureContext(
            wt=p.wt,
            mut=p.mut,
            plm_llr=scan.llr_of(index, p.mut),
            plm_sensitivity=float(scan.sensitivity[index]),
            min_dist_partner=geom.min_dist_partner,
            contacts_partner=float(geom.contacts_partner),
            neighbour_count=float(geom.neighbour_count),
            centroid_depth=geom.centroid_depth,
        )

        record = {
            "group": pdb,
            "label": str(p),
            "chain": chain,
            "index": index,
            "wt": p.wt,
            "mut": p.mut,
            "ddg": ddg,
            "censored": bool(abs(ddg) >= CENSOR_VALUE),
            "structure_source": "crystal" if path.name == f"{pdb}.pdb" else "homology",
            "protein_1": str(row.get("Protein-1", "")),
            "protein_2": str(row.get("Protein-2", "")),
            "assay": str(row.get("Assay Name", "")),
        }
        record.update(dict(zip(FEATURE_NAMES, featurise(ctx))))
        records.append(record)

    table = pd.DataFrame.from_records(records)
    report.rows_out = len(table)
    if verbose:
        print(report.summary())
    return table, report


def load_xy(
    table: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the table into (X, y, groups) in a fixed, checked column order."""
    missing = [c for c in FEATURE_NAMES if c not in table.columns]
    if missing:
        raise ValueError(f"feature columns missing from table: {missing}")
    X = table[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = table["ddg"].to_numpy(dtype=np.float64)
    groups = table["group"].to_numpy()
    return X, y, groups
