"""Multi-objective selection: Pareto fronts instead of a weighted sum.

The usual way to rank on several objectives is to normalise each and add them
up with weights:

    score = w1 * affinity + w2 * developability + w3 * foldability

Linear scalarisation. It is simple, fast, and with calibrated weights often
the right engineering call. Three properties make it the wrong default here:

1. The weights are a scientific decision that looks like a config detail.
   Moving w2 from 0.3 to 0.4 changes which molecule gets made, so the
   reasoning for 0.3 has to live somewhere a reviewer will find it.
2. It returns one point. The biologist never learns there was a candidate
   with slightly worse affinity and far fewer liabilities; the sum already
   threw it away.
3. It cannot reach concave regions of the trade-off surface at all. Some
   genuinely optimal candidates are unreachable by *any* positive weights.
   That is a fact about scalarisation, not a tuning problem.

Instead: A dominates B if A is at least as good on every objective and
strictly better on one. If A dominates B, B can be dropped with no value
judgement -- there is no preference under which B is the right choice. What
nothing dominates is the Pareto front, and it is the complete set of real
trade-offs, derived without weights. Handing the front to the team makes the
choice between "tightest binder" and "cleanest molecule" an explicit
programme decision by people who know the risk tolerance, instead of an
implicit one made by a number in a config file.

When the front is bigger than the plate, rank within it by crowding distance
to get a spread of distinct trade-offs rather than ten near-identical designs.
That is NSGA-II's selection step without the evolutionary machinery, which we
do not need because the candidate set is small enough to enumerate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Objective:
    """One axis of the trade-off.

    `minimise` records the direction so that every call site stops having to
    remember whether lower ddG is better (it is) or whether higher LLR is
    better (it is). Sign errors in multi-objective code are both easy to make
    and nearly impossible to spot in the output.
    """

    name: str
    minimise: bool
    label: str = ""

    def oriented(self, values: np.ndarray) -> np.ndarray:
        """Return values flipped so that smaller is always better."""
        return values if self.minimise else -values


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """True if `a` dominates `b`. Both must already be minimisation-oriented."""
    at_least_as_good = all(x <= y for x, y in zip(a, b))
    strictly_better = any(x < y for x, y in zip(a, b))
    return at_least_as_good and strictly_better


def non_dominated_sort(points: np.ndarray) -> List[np.ndarray]:
    """Partition rows into successive Pareto fronts.

    `points` must be minimisation-oriented, shape (n, n_objectives). Returns a
    list of index arrays: fronts[0] is the Pareto front, fronts[1] is the front
    once fronts[0] is removed, and so on. Having the later fronts is what lets
    you fill a shortlist of fixed size when the true front is too small.

    O(n^2 * m). Our candidate sets are thousands at most, so the simple
    algorithm is the right one; NSGA-II's fast sort matters at population
    sizes we never reach.
    """
    n = len(points)
    if n == 0:
        return []

    domination_count = np.zeros(n, dtype=int)
    dominated_by: List[List[int]] = [[] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            if dominates(points[i], points[j]):
                dominated_by[i].append(j)
                domination_count[j] += 1
            elif dominates(points[j], points[i]):
                dominated_by[j].append(i)
                domination_count[i] += 1

    fronts: List[np.ndarray] = []
    current = np.where(domination_count == 0)[0]
    remaining = domination_count.copy()

    while len(current) > 0:
        fronts.append(current)
        nxt: List[int] = []
        for i in current:
            for j in dominated_by[i]:
                remaining[j] -= 1
                if remaining[j] == 0:
                    nxt.append(j)
        current = np.array(sorted(nxt), dtype=int)

    return fronts


def crowding_distance(points: np.ndarray) -> np.ndarray:
    """NSGA-II crowding distance: how isolated each point is on its front.

    Used to pick a *spread* of trade-offs rather than a cluster. Boundary
    points get infinite distance so the extremes -- the tightest binder and
    the cleanest molecule -- are always retained; those are the two candidates
    a programme team most wants to see.
    """
    n, m = points.shape
    if n == 0:
        return np.zeros(0)
    if n <= 2:
        return np.full(n, np.inf)

    distance = np.zeros(n)
    for axis in range(m):
        order = np.argsort(points[:, axis])
        values = points[order, axis]
        distance[order[0]] = np.inf
        distance[order[-1]] = np.inf
        spread = values[-1] - values[0]
        if spread <= 0:
            continue
        for k in range(1, n - 1):
            distance[order[k]] += (values[k + 1] - values[k - 1]) / spread
    return distance


def select(
    scores: Dict[str, np.ndarray],
    objectives: Sequence[Objective],
    k: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rank candidates by Pareto front, then by crowding within each front.

    Returns (order, front_index, crowding) where `order` is the selection
    order, truncated to `k` if given.
    """
    matrix = np.column_stack(
        [obj.oriented(np.asarray(scores[obj.name], dtype=float)) for obj in objectives]
    )

    fronts = non_dominated_sort(matrix)
    front_index = np.full(len(matrix), -1, dtype=int)
    crowding = np.zeros(len(matrix))

    order: List[int] = []
    for rank, front in enumerate(fronts):
        front_index[front] = rank
        d = crowding_distance(matrix[front])
        crowding[front] = d
        # Most isolated first, so a truncated shortlist spans the front.
        order.extend(front[np.argsort(-d)].tolist())

    selected = np.array(order, dtype=int)
    if k is not None:
        selected = selected[:k]
    return selected, front_index, crowding
