"""Pareto sorting: correctness on cases where the answer is known by hand.

Multi-objective bugs are silent -- a sign error produces a confident shortlist
of the worst candidates. So these tests check hand-computable cases rather
than just asserting the code runs.
"""

import numpy as np

from abopt.pareto import (
    Objective,
    crowding_distance,
    dominates,
    non_dominated_sort,
    select,
)


def test_dominates_basic():
    assert dominates([1.0, 1.0], [2.0, 2.0])
    assert dominates([1.0, 2.0], [1.0, 3.0])       # equal on one, better on other
    assert not dominates([1.0, 1.0], [1.0, 1.0])   # identical: no domination
    assert not dominates([1.0, 3.0], [2.0, 2.0])   # a trade-off, neither dominates
    assert not dominates([2.0, 2.0], [1.0, 1.0])


def test_non_dominated_sort_known_case():
    # Minimisation. Points A(1,4) B(2,2) C(4,1) form the front;
    # D(3,3) is dominated by B; E(5,5) is dominated by everything.
    points = np.array([[1.0, 4.0], [2.0, 2.0], [4.0, 1.0], [3.0, 3.0], [5.0, 5.0]])
    fronts = non_dominated_sort(points)
    assert sorted(fronts[0].tolist()) == [0, 1, 2]
    assert sorted(fronts[1].tolist()) == [3]
    assert sorted(fronts[2].tolist()) == [4]


def test_every_point_lands_in_exactly_one_front():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(60, 3))
    fronts = non_dominated_sort(points)
    allocated = sorted(int(i) for front in fronts for i in front)
    assert allocated == list(range(60))


def test_single_objective_front_is_the_minimum():
    points = np.array([[3.0], [1.0], [2.0]])
    fronts = non_dominated_sort(points)
    assert fronts[0].tolist() == [1]


def test_crowding_distance_keeps_boundaries():
    points = np.array([[0.0, 3.0], [1.0, 2.0], [2.0, 1.0], [3.0, 0.0]])
    d = crowding_distance(points)
    assert np.isinf(d[0]) and np.isinf(d[3])
    assert np.isfinite(d[1]) and np.isfinite(d[2])


def test_objective_orientation_flips_maximisation():
    maximise = Objective("llr", minimise=False)
    minimise = Objective("ddg", minimise=True)
    values = np.array([1.0, -2.0])
    assert np.allclose(maximise.oriented(values), [-1.0, 2.0])
    assert np.allclose(minimise.oriented(values), [1.0, -2.0])


def test_select_respects_direction():
    """A maximised objective must not be ranked as if lower were better."""
    scores = {
        "ddg": np.array([-1.0, 0.0, 1.0]),   # minimise: index 0 best
        "llr": np.array([-5.0, 0.0, 5.0]),   # maximise: index 2 best
    }
    objectives = [Objective("ddg", True), Objective("llr", False)]
    order, front, _ = select(scores, objectives)
    # 0 is best on ddg, 2 is best on llr, 1 is in between and dominated by
    # neither on both axes -- all three are mutually non-dominated.
    assert set(front.tolist()) == {0}
    assert sorted(order.tolist()) == [0, 1, 2]


def test_select_truncates_to_k():
    rng = np.random.default_rng(1)
    scores = {"a": rng.normal(size=40), "b": rng.normal(size=40)}
    objectives = [Objective("a", True), Objective("b", True)]
    order, _, _ = select(scores, objectives, k=7)
    assert len(order) == 7
    assert len(set(order.tolist())) == 7


def test_dominated_point_never_outranks_its_dominator():
    scores = {
        "a": np.array([1.0, 2.0, 1.5]),
        "b": np.array([1.0, 2.0, 1.5]),
    }
    objectives = [Objective("a", True), Objective("b", True)]
    order, front, _ = select(scores, objectives)
    assert front[0] == 0
    assert order.tolist().index(0) < order.tolist().index(2) < order.tolist().index(1)
