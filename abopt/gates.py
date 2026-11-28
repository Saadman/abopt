"""Stage gates: the explicit criteria for advancing a candidate.

Why gates are written in code
-----------------------------
Every campaign has stage gates. The question is whether they are written down
or improvised in a meeting. Improvised gates have three failure modes that
are well worth avoiding:

- They drift. The threshold that stopped a molecule in March quietly becomes
  acceptable in September, because the programme needs a lead.
- They are applied inconsistently between candidates, which destroys any
  ability to compare rounds.
- They cannot be audited. When a lead fails in development, nobody can
  reconstruct what was known at the point it was advanced.

Putting them in a config file with a version number fixes all three. It also
makes the gate a reviewable scientific object: a colleague can disagree with
`max_liability_burden = 8.0` and argue for 6.0, which is a much better
conversation than discovering the number never existed.

Thresholds, and their justification
-----------------------------------
The defaults below are defensible starting points, not universal truths, and
the right values depend on the programme's modality, route of administration
and risk tolerance. Each carries its reasoning so that changing it is an
informed act. In a real campaign these are calibrated against the historical
internal dataset -- "what did molecules that survived development look like at
this stage" -- which is a far better basis than anyone's intuition.

The important structural point: gates are *filters*, applied before ranking.
A candidate that fails a hard gate is not a low-ranked candidate, it is not a
candidate. Mixing the two -- by adding a penalty to a score instead of
filtering -- lets a molecule with a disqualifying liability outrank a clean one
on the strength of a predicted affinity gain, which is precisely the trade
nobody would make if it were stated out loud.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .antibody import Variant
from .liabilities import assess


@dataclass
class GateCriteria:
    """Hard filters for advancing a design to synthesis.

    Every field is a published, inspectable decision.
    """

    # Predicted affinity. We ask for a real improvement rather than parity,
    # because the surrogate's error (RMSE ~2 kcal/mol under honest validation)
    # is larger than this threshold -- so this gate is doing prioritisation,
    # not verification, and the margin should not be mistaken for confidence.
    max_pred_ddg: float = -0.1

    # Developability. The parent's own burden is the reference point: we are
    # willing to accept a molecule no worse than the approved drug we started
    # from, and reluctant to accept one materially worse.
    max_liability_burden_ratio: float = 1.15

    # No new liability inside a CDR, at all. This is stricter than the burden
    # ratio and deliberately so: a new N-glycosylation sequon or NG motif in a
    # binding loop is a specific, well-documented route to losing potency on
    # the shelf, and it is trivially avoidable at design time.
    forbid_new_cdr_liabilities: bool = True

    # Foldability floor. A summed LLR this far below zero means the language
    # model considers the design implausible as a protein sequence. Loose,
    # because CDRs are where the model is least trustworthy.
    min_plm_llr: float = -8.0

    # Parsimony. Each additional mutation adds immunogenicity risk and moves
    # the molecule further from its humanised framework.
    max_mutations: int = 2

    # Isoelectric point window. Above ~9.0 correlates with faster clearance
    # and more off-target tissue binding; below ~6.0 risks low net charge at
    # formulation pH and therefore aggregation.
    pi_range: Tuple[float, float] = (6.0, 9.0)

    def as_dict(self) -> Dict:
        return {
            "max_pred_ddg": self.max_pred_ddg,
            "max_liability_burden_ratio": self.max_liability_burden_ratio,
            "forbid_new_cdr_liabilities": self.forbid_new_cdr_liabilities,
            "min_plm_llr": self.min_plm_llr,
            "max_mutations": self.max_mutations,
            "pi_range": list(self.pi_range),
        }


@dataclass
class GateResult:
    """Why a candidate passed or failed. The reasons are the useful part."""

    variant: Variant
    passed: bool
    failures: List[str] = field(default_factory=list)


def _cdr_liability_keys(antibody, vh: str, vl: str) -> set:
    report = assess(antibody, vh=vh, vl=vl)
    return {(l.chain, l.index, l.kind) for l in report.in_cdrs()}


def apply_gates(
    antibody,
    variants: Sequence[Variant],
    criteria: Optional[GateCriteria] = None,
) -> Tuple[List[Variant], List[GateResult]]:
    """Filter variants through the gates, recording every reason for failure.

    Returns (passing_variants, all_results). The full results list is the
    audit trail: the counts of which gate rejected what is how you notice that
    a threshold is miscalibrated. If 99% of a library fails one gate, either
    the gate is wrong or the library generator is, and you want to know which
    before you conclude there were no good designs.
    """
    criteria = criteria or GateCriteria()

    parent_report = assess(antibody)
    parent_burden = max(parent_report.weighted_burden, 1e-9)
    parent_cdr = _cdr_liability_keys(antibody, antibody.vh, antibody.vl)

    results: List[GateResult] = []
    for variant in variants:
        failures: List[str] = []
        scores = variant.scores

        pred = scores.get("pred_ddg")
        if pred is not None and pred > criteria.max_pred_ddg:
            failures.append(
                f"pred_ddg {pred:+.2f} > {criteria.max_pred_ddg:+.2f} kcal/mol"
            )

        burden = scores.get("liability_burden")
        if burden is not None:
            ratio = burden / parent_burden
            if ratio > criteria.max_liability_burden_ratio:
                failures.append(
                    f"liability burden {ratio:.2f}x parent "
                    f"> {criteria.max_liability_burden_ratio:.2f}x"
                )

        if criteria.forbid_new_cdr_liabilities:
            vh, vl = variant.sequences()
            new = _cdr_liability_keys(antibody, vh, vl) - parent_cdr
            if new:
                kinds = sorted({k for _, _, k in new})
                failures.append(f"introduces CDR liability: {', '.join(kinds)}")

        llr = scores.get("plm_llr")
        if llr is not None and llr < criteria.min_plm_llr:
            failures.append(f"plm_llr {llr:.2f} < {criteria.min_plm_llr:.2f}")

        if variant.n_mut > criteria.max_mutations:
            failures.append(f"{variant.n_mut} mutations > {criteria.max_mutations}")

        pi = scores.get("pi_vh")
        if pi is not None and not (criteria.pi_range[0] <= pi <= criteria.pi_range[1]):
            failures.append(f"pI(VH) {pi:.2f} outside {criteria.pi_range}")

        results.append(GateResult(variant, not failures, failures))

    return [r.variant for r in results if r.passed], results


def failure_summary(results: Sequence[GateResult]) -> List[Tuple[str, int]]:
    """How many candidates each gate rejected, most-rejecting first.

    Read this every run. It is the cheapest diagnostic in the pipeline and it
    catches both miscalibrated thresholds and a broken library generator.
    """
    counts: Dict[str, int] = {}
    for result in results:
        for failure in result.failures:
            # Collapse the numeric detail so the categories aggregate.
            key = failure.split(" ")[0]
            if failure.startswith("introduces CDR liability"):
                key = "introduces CDR liability"
            counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])
