"""The end-to-end campaign: every stage in order, in one readable function.

Single entry point for the whole pipeline, which also makes this file the
architecture diagram. Read it top to bottom, then follow whichever call
interests you.

    S0  load the scaffold, annotate its loops          antibody / anatomy
    S1  score every substitution with a language model plm
    S2  interface geometry from the complex            structure
    S3  train the affinity surrogate on public data    dataset / surrogate
    S4  propose a candidate library and score it       design
    S5  filter through explicit stage gates            gates
    S6  select a diverse shortlist from the front      pareto
    S7  emit the plate to be made and measured         (cli writes it out)

S7 is the point. The output is not a molecule, it is an experiment: a ranked,
diverse, gate-passing set small enough to express and assay. Measurements come
back, the surrogate retrains with the new complex as its own CV group, and the
next round is better. That loop -- design, build, test, learn -- is the
product; a single pass through it is just a shortlist.

Note S3 and S4 are fused in the timing log: the surrogate has to exist before
the library can be scored, and in a second round you re-enter here, not at S0,
because the scaffold scan and geometry have not changed.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .antibody import Antibody, Variant
from .design import (
    DesignContext,
    candidate_positions,
    double_mutants,
    score_variants,
    single_mutants,
)
from .gates import GateCriteria, GateResult, apply_gates, failure_summary
from .liabilities import assess
from .pareto import Objective, select
from .plm import scan_antibody
from .structure import geometry_for_chain, load_complex

# The objectives, declared once. Order is the order of the Pareto comparison
# and therefore part of the reproducible record.
OBJECTIVES: Tuple[Objective, ...] = (
    Objective("pred_ddg", minimise=True, label="predicted ddG (kcal/mol)"),
    Objective("liability_burden", minimise=True, label="developability liabilities"),
    Objective("plm_llr", minimise=False, label="language-model plausibility"),
    Objective("n_mut", minimise=True, label="mutation count"),
)


@dataclass
class RunManifest:
    """Everything needed to reproduce a run, recorded at run time.

    Written next to the results. The rule this encodes: a result you cannot
    regenerate is an anecdote. Capturing the git commit, the config, the
    library versions and the random seeds costs almost nothing and is the
    difference between a pipeline and a notebook.
    """

    started: str
    finished: str = ""
    git_commit: str = ""
    git_dirty: bool = False
    python: str = ""
    platform: str = ""
    packages: Dict[str, str] = field(default_factory=dict)
    config: Dict = field(default_factory=dict)
    config_file: Dict[str, str] = field(default_factory=dict)
    cli_overrides: Dict = field(default_factory=dict)
    inputs: Dict[str, Dict[str, object]] = field(default_factory=dict)
    stages: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)

    @staticmethod
    def begin(
        config: Dict,
        config_path: Optional[str | pathlib.Path] = None,
        cli_overrides: Optional[Dict] = None,
        input_paths: Sequence[str | pathlib.Path] = (),
    ) -> "RunManifest":
        manifest = RunManifest(
            started=time.strftime("%Y-%m-%dT%H:%M:%S"),
            python=sys.version.split()[0],
            platform=f"{platform.system()} {platform.machine()}",
            config=config,
        )
        manifest.git_commit, manifest.git_dirty = _git_state()
        manifest.packages = _package_versions()
        manifest.cli_overrides = dict(cli_overrides or {})
        if config_path:
            manifest.config_file = _file_fingerprint(config_path)
        manifest.inputs = {
            str(path): _file_fingerprint(path) for path in input_paths if path
        }
        return manifest

    def end(self) -> "RunManifest":
        self.finished = time.strftime("%Y-%m-%dT%H:%M:%S")
        return self

    def write(self, path: str | pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=2, default=str))


def _file_fingerprint(path: str | pathlib.Path) -> Dict[str, object]:
    """SHA-256, size and mtime of an input file.

    The commit pins the code, this pins the data. Needed because
    abbind_features.csv is derived: rebuild it with a different PLM or a
    different structure set and you get the same filename, different numbers.
    """
    p = pathlib.Path(path)
    if not p.exists():
        return {"present": False}
    digest = hashlib.sha256()
    with p.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return {
        "present": True,
        "sha256": digest.hexdigest(),
        "bytes": p.stat().st_size,
        "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime)),
    }


def _git_state() -> Tuple[str, bool]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=pathlib.Path(__file__).parent,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
            cwd=pathlib.Path(__file__).parent,
        ).stdout.strip()
        return commit or "unknown", bool(status)
    except Exception:
        return "unknown", False


def _package_versions() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name in ("numpy", "pandas", "sklearn", "torch", "transformers"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "?")
        except Exception:
            out[name] = "absent"
    return out


@dataclass
class CampaignResult:
    antibody: Antibody
    shortlist: List[Variant]
    all_variants: List[Variant]
    gate_results: List[GateResult]
    front_index: np.ndarray
    manifest: RunManifest
    parent_liabilities: object = None

    def shortlist_table(self) -> List[Dict]:
        rows = []
        for rank, variant in enumerate(self.shortlist, start=1):
            rows.append(
                {
                    "rank": rank,
                    "design_seq": variant.label,
                    "design_author": "+".join(
                        self.antibody.author_label(m) or "?" for m in variant.mutations
                    ),
                    "loops": ",".join(variant.touches()),
                    "pred_ddg": round(variant.scores.get("pred_ddg", float("nan")), 2),
                    "liab_burden": round(variant.scores.get("liability_burden", 0.0), 2),
                    "plm_llr": round(variant.scores.get("plm_llr", 0.0), 2),
                    "n_mut": int(variant.scores.get("n_mut", 0)),
                    "pi_vh": round(variant.scores.get("pi_vh", 0.0), 2),
                }
            )
        return rows


def run(
    antibody_path: str | pathlib.Path,
    structure_path: str | pathlib.Path,
    antigen_chains: Sequence[str],
    surrogate: Optional[object] = None,
    criteria: Optional[GateCriteria] = None,
    shortlist_size: int = 24,
    max_dist: float = 8.0,
    include_doubles: bool = True,
    plm_model: str = "650M",
    plm_mode: str = "masked",
    cache_dir: str = ".cache",
    verbose: bool = True,
    config_path: Optional[str | pathlib.Path] = None,
    cli_overrides: Optional[Dict] = None,
    features_path: Optional[str | pathlib.Path] = None,
) -> CampaignResult:
    """Run the full campaign on one scaffold."""
    config = {
        "antibody_path": str(antibody_path),
        "structure_path": str(structure_path),
        "antigen_chains": list(antigen_chains),
        "shortlist_size": shortlist_size,
        "max_dist": max_dist,
        "include_doubles": include_doubles,
        "plm_model": plm_model,
        "plm_mode": plm_mode,
        "criteria": (criteria or GateCriteria()).as_dict(),
    }
    manifest = RunManifest.begin(
        config,
        config_path=config_path,
        cli_overrides=cli_overrides,
        input_paths=[antibody_path, structure_path, features_path],
    )

    def stage(name: str, t0: float) -> None:
        manifest.stages[name] = round(time.time() - t0, 2)
        if verbose:
            print(f"  [{manifest.stages[name]:6.2f}s] {name}")

    if verbose:
        print("abopt campaign")

    # -- S0 scaffold ------------------------------------------------------
    t0 = time.time()
    antibody = Antibody.from_json(antibody_path)
    parent_liabilities = assess(antibody)
    stage("S0 load scaffold and annotate CDRs", t0)
    if verbose:
        for chain, name, lo, hi, seq in antibody.cdr_table():
            print(f"         {name} ({chain}) {lo}-{hi}  {seq}")

    # -- S1 language model ------------------------------------------------
    t0 = time.time()
    scans = scan_antibody(antibody, model=plm_model, mode=plm_mode, cache_dir=cache_dir)
    stage("S1 language-model scan", t0)

    # -- S2 geometry ------------------------------------------------------
    t0 = time.time()
    cx = load_complex(structure_path)
    # Hand the structure's own residue numbering to the antibody so that every
    # design can be reported in the scheme the wet lab and the literature use,
    # not only in our internal sequence offsets.
    antibody.attach_numbering(
        {
            chain: [(r.number, r.insertion) for r in cx.by_chain.get(chain, [])]
            for chain in ("H", "L")
        }
    )
    geometry = {
        "H": geometry_for_chain(cx, "H", antigen_chains),
        "L": geometry_for_chain(cx, "L", antigen_chains),
    }
    stage("S2 interface geometry", t0)

    ctx = DesignContext(
        antibody=antibody, scans=scans, geometry=geometry, surrogate=surrogate
    )

    # -- S4 library -------------------------------------------------------
    t0 = time.time()
    positions = candidate_positions(ctx, max_dist=max_dist)
    singles = single_mutants(ctx, positions)
    singles = score_variants(ctx, singles)
    variants: List[Variant] = list(singles)
    if include_doubles and surrogate is not None:
        doubles = score_variants(ctx, double_mutants(ctx, singles))
        variants += doubles
    stage("S3+S4 propose and score library", t0)
    manifest.counts["positions"] = len(positions)
    manifest.counts["singles"] = len(singles)
    manifest.counts["variants"] = len(variants)
    if verbose:
        print(
            f"         {len(positions)} positions within {max_dist} A -> "
            f"{len(variants)} candidates"
        )

    # -- S5 gates ---------------------------------------------------------
    t0 = time.time()
    passing, gate_results = apply_gates(antibody, variants, criteria)
    stage("S5 stage gates", t0)
    manifest.counts["passing_gates"] = len(passing)
    if verbose:
        print(f"         {len(passing)}/{len(variants)} passed all gates")
        for reason, count in failure_summary(gate_results):
            print(f"           rejected {count:5d}  {reason}")

    # -- S6 Pareto selection ----------------------------------------------
    t0 = time.time()
    if passing:
        scores = {
            obj.name: np.array([v.scores.get(obj.name, 0.0) for v in passing])
            for obj in OBJECTIVES
        }
        order, front_index, _ = select(scores, OBJECTIVES, k=shortlist_size)
        shortlist = [passing[i] for i in order]
    else:
        shortlist, front_index = [], np.zeros(0, dtype=int)
    stage("S6 Pareto selection", t0)
    manifest.counts["shortlist"] = len(shortlist)

    return CampaignResult(
        antibody=antibody,
        shortlist=shortlist,
        all_variants=variants,
        gate_results=gate_results,
        front_index=front_index,
        manifest=manifest.end(),
        parent_liabilities=parent_liabilities,
    )
