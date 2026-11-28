"""Multi-objective selection: Pareto fronts instead of a weighted sum.

The problem with weighted sums
------------------------------
The obvious way to rank candidates on several objectives is to normalise each
one and add them up with weights:

    score = w1 * affinity + w2 * developability + w3 * foldability

This is called linear scalarisation, and it is what most pipelines do,
including one the author built for mRNA construct optimisation (seven
objectives, seven hand-set weights). It works, and it has three problems that
are invisible from inside it:

1. The weights are an undeclared scientific decision. Changing w2 from 0.3 to
   0.4 changes which molecule gets made, and nobody writes down why it was 0.3.
2. It returns one point. The biologist never sees that there was a candidate
   with slightly worse affinity and far fewer liabilities, because the sum
   already discarded it.
3. It cannot reach concave regions of the trade-off surface at all. There are
   genuinely optimal candidates that no choice of positive weights will ever
   select -- a mathematical fact about scalarisation, not a tuning problem.

What a Pareto front gives instead
---------------------------------
Candidate A *dominates* candidate B if A is at least as good as B on every
objective and strictly better on at least one. If A dominates B then B can be
discarded without any value judgement at all -- there is no preference under
which B is the right choice.

The candidates that nothing dominates form the Pareto front. It is the
complete set of real trade-offs, derived without weights. You hand the front
to the team, and the choice between "tightest binder" and "cleanest molecule"
becomes an explicit programme decision made by people who know the programme's
risk tolerance, rather than an implicit one made by a number in a config file.

Non-dominated sorting also gives a useful fallback: when the front is larger
than the number of molecules you can make, rank *within* the front by crowding
distance to pick a spread of distinct trade-offs rather than ten near-identical
designs. That is the selection step of NSGA-II, used here without the
evolutionary machinery around it, because our candidate set is small enough to
enumerate.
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
