"""Generate and score candidate designs for the scaffold antibody.

Where this sits in the campaign
-------------------------------
Stages 0-2 established what we are working with: the scaffold, its loops, its
liabilities, an interface geometry, and a trained ddG surrogate. This module
is Stage 3 -- propose a library of variants and rank them.

Two things a naive version gets wrong
-------------------------------------
First, enumerating everything. Six CDRs in trastuzumab are 60 positions, so
there are 60 * 19 = 1,140 single mutants and about 650,000 doubles. The
doubles are already past what you would synthesise, and triples are past what
you can score. So the candidate set has to be *constructed*, not enumerated:
single mutants everywhere, and doubles only between positions that each look
promising on their own.

Second, treating all positions as equal. A position buried in the framework,
or one far from the interface, is not worth a slot in the library. We use
interface proximity to focus the search, which is the same logic a structural
biologist applies by eye when they look at the complex.

What "promising" means here, and the honest caveat
--------------------------------------------------
Candidate ranking uses the surrogate from `surrogate.py`, whose leave-one-
complex-out performance is a within-complex Spearman of about 0.36 -- roughly
equal to simply counting interface contacts, and with high variance between
targets. So this ranking is a *prioritisation*, worth maybe a two-fold
enrichment of hits over random picking. It is not a prediction of affinity,
and the module reports predicted ddG with that caveat attached rather than as
a number to be believed.

That is also exactly why the output of this stage is a plate to be measured
and not a molecule to be developed. The ranking earns its keep by making the
first experimental round more informative, and the data from that round is
what makes the next ranking better.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .anatomy import AMINO_ACIDS
from .antibody import Antibody, Mutation, Variant
from .features import FEATURE_NAMES, FeatureContext, featurise
from .liabilities import assess
from .plm import ScanResult
from .structure import GeometryFeatures


@dataclass
class DesignContext:
    """Everything needed to score a design, assembled once."""

    antibody: Antibody
    scans: Dict[str, ScanResult]
    geometry: Dict[str, Dict[int, GeometryFeatures]]
    surrogate: Optional[object] = None

    def features_for(self, mutation: Mutation) -> List[float]:
        scan = self.scans[mutation.chain]
        geom = self.geometry[mutation.chain].get(mutation.index)
        if geom is None:
            # No coordinates for this residue: it was disordered in the
            # structure. We refuse rather than substitute a default, because a
            # fabricated distance would place the residue wherever the default
            # happens to put it.
            raise KeyError(
                f"no geometry for {mutation.chain}:{mutation.index}; "
                "residue not observed in the structure"
            )
        ctx = FeatureContext(
            wt=mutation.wt,
            mut=mutation.mut,
            plm_llr=scan.llr_of(mutation.index, mutation.mut),
            plm_sensitivity=float(scan.sensitivity[mutation.index]),
            min_dist_partner=geom.min_dist_partner,
            contacts_partner=float(geom.contacts_partner),
            neighbour_count=float(geom.neighbour_count),
            centroid_depth=geom.centroid_depth,
        )
        return featurise(ctx)

    def predict_ddg(self, mutations: Sequence[Mutation]) -> float:
        """Predicted ddG, kcal/mol. Negative is improved binding.

        For multi-mutants we sum the single-mutation predictions, which
        assumes additivity. That assumption is wrong in a specific and
        important way: real double mutants in CDRs show epistasis, often
        because two residues touch the same part of the antigen. AB-Bind
        contains 456 multi-mutants we could have used to model this and did
        not, because with 28 complexes there is not enough data to fit an
        interaction term that generalises. Flagged in the risk table and left
        as the clearest next piece of work.
        """
        if self.surrogate is None:
            raise RuntimeError("no surrogate attached to this DesignContext")
        X = np.array([self.features_for(m) for m in mutations], dtype=float)
        return float(np.sum(self.surrogate.predict(X)))

    def plm_penalty(self, mutations: Sequence[Mutation]) -> float:
        """Summed LLR of the mutations. Higher is more plausible.

        Used as a foldability and expression prior, not as an affinity signal.
        The distinction is measured, not assumed: see `evaluate.py`.
        """
        return float(
            sum(self.scans[m.chain].llr_of(m.index, m.mut) for m in mutations)
        )


# --------------------------------------------------------------------------
# Library construction
# --------------------------------------------------------------------------
def candidate_positions(
    ctx: DesignContext,
    max_dist: float = 8.0,
    loops: Optional[Iterable[str]] = None,
) -> List[Tuple[str, int]]:
    """CDR positions close enough to the antigen to be worth mutating.

    8 A to the nearest partner atom is a deliberately generous cutoff. Direct
    contacts are under 5 A, but second-shell residues matter too: they
    position the contacting residues and tune the local electrostatics without
    touching the antigen themselves. Restricting to 5 A would discard a
    well-documented source of affinity gains.
    """
    out: List[Tuple[str, int]] = []
    for chain, index in ctx.antibody.designable_positions(loops=loops):
        geom = ctx.geometry.get(chain, {}).get(index)
        if geom is None:
            continue
        if geom.min_dist_partner <= max_dist:
            out.append((chain, index))
    return out


def single_mutants(
    ctx: DesignContext,
    positions: Sequence[Tuple[str, int]],
    min_llr: float = -6.0,
    forbid: Sequence[str] = ("C", "P", "M", "W"),
) -> List[Variant]:
    """All single substitutions at the given positions, lightly filtered.

    `forbid` excludes substitutions *to* residues that create known problems
    rather than solve them:
      C -- a free thiol, which scrambles disulfides and makes covalent dimers
      P -- removes a backbone amide and rigidly constrains the loop
      M, W -- oxidation-prone, so introducing one into a CDR trades an
              affinity gain for a storage-stability liability

    `min_llr` drops substitutions the language model considers wildly
    implausible. This is the one job the PLM is genuinely good at here: it is
    a weak affinity predictor but a reasonable detector of sequences that do
    not look like proteins. The threshold is loose on purpose, because a
    tighter one would filter out exactly the unusual CDR residues that
    affinity maturation tends to find.
    """
    antibody = ctx.antibody
    out: List[Variant] = []
    for chain, index in positions:
        wt = antibody.sequence(chain)[index]
        scan = ctx.scans[chain]
        for mut in AMINO_ACIDS:
            if mut == wt or mut in forbid:
                continue
            if scan.llr_of(index, mut) < min_llr:
                continue
            out.append(Variant(antibody, (Mutation(chain, index, wt, mut),)))
    return out


def double_mutants(
    ctx: DesignContext,
    singles: Sequence[Variant],
    top_n: int = 24,
    max_pairs: int = 400,
    min_separation: int = 2,
) -> List[Variant]:
    """Combine the best singles pairwise.

    Only the `top_n` singles are combined, and only across different positions
    separated by at least `min_separation` residues. The separation rule is a
    cheap stand-in for structural independence: adjacent residues in the same
    loop are very likely to interact, so a model that assumes additivity will
    be at its least reliable exactly there.
    """
    ranked = sorted(singles, key=lambda v: v.scores.get("pred_ddg", 0.0))[:top_n]
    out: List[Variant] = []
    for i in range(len(ranked)):
        for j in range(i + 1, len(ranked)):
            a = ranked[i].mutations[0]
            b = ranked[j].mutations[0]
            if a.chain == b.chain and abs(a.index - b.index) < min_separation:
                continue
            if a.chain == b.chain and a.index == b.index:
                continue
            out.append(Variant(ctx.antibody, (a, b)))
            if len(out) >= max_pairs:
                return out
    return out


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def score_variants(ctx: DesignContext, variants: Sequence[Variant]) -> List[Variant]:
    """Attach every objective to each variant.

    Objectives, and why each is here:

    `pred_ddg`        predicted change in binding free energy. Minimise.
    `liability_burden` weighted developability liabilities of the *mutant*
                      sequence, so a design that introduces an NG motif pays
                      for it and one that removes the parent's pays less.
                      Minimise.
    `plm_llr`         foldability/plausibility prior. Maximise.
    `n_mut`           number of mutations. Minimise -- not because mutations
                      are bad, but because each one is a risk that is not
                      visible in the other objectives: immunogenicity, and
                      divergence from the humanised framework the molecule was
                      engineered onto. Parsimony is a real objective.
    """
    for variant in variants:
        vh, vl = variant.sequences()
        report = assess(ctx.antibody, vh=vh, vl=vl)
        variant.scores["liability_burden"] = report.weighted_burden
        variant.scores["plm_llr"] = ctx.plm_penalty(variant.mutations)
        variant.scores["n_mut"] = float(variant.n_mut)
        variant.scores["pi_vh"] = report.pi_vh
        variant.scores["patch_h"] = report.patch_h
        if ctx.surrogate is not None:
            variant.scores["pred_ddg"] = ctx.predict_ddg(variant.mutations)
    return list(variants)
