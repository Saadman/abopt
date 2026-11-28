"""The supervised ddG model, and the validation protocol that keeps it honest.

Why a supervised model at all
-----------------------------
`evaluate.py` measures what the language model alone can do on antibody
binding data, and the answer is close to nothing: Spearman ~0.03 against real
SPR measurements on trastuzumab. That is not a failure of the language model;
it is a statement about what it was trained to know. Evolutionary likelihood
is not binding affinity, and CDRs are not evolutionarily conserved.

Affinity has to be learned from affinity measurements. That is what this does.

Model choice, and why not something larger
------------------------------------------
Gradient-boosted trees on ~600 rows with 26 interpretable features. The
alternatives and why they lose here:

- A deep network: 595 examples cannot support it. It would memorise.
- A structure-aware GNN over the interface: the right answer with 50,000
  measurements, and the direction to go as internal data accumulates. With
  this much data its inductive bias is not worth its parameter count.
- Fine-tuning a protein language model: same problem, and the negative result
  in `evaluate.py` suggests the representation is not aligned to the task to
  begin with.
- Linear regression: included as a baseline precisely because it is a fair
  fight at this sample size, and if it ties the boosted model that is worth
  knowing.

Trees also handle the heavily skewed, censored target without transformation,
and they give per-feature importances that a biologist can argue with.

The validation protocol is the actual contribution
--------------------------------------------------
Any of these models can be made to look good with a random train/test split.
Mutations in the same complex share an antigen, an interface, an assay
protocol and usually a single publication. A random split puts near-duplicate
rows on both sides, and the model gets credit for recognising the complex
rather than for understanding mutation effects.

`GroupKFold` on the PDB id is therefore the only split reported as the
headline number. The random-split number is computed too, and reported
alongside, because the *gap between them* is the quantity that tells you how
much of your apparent performance was leakage. Reporting one without the other
is how pipelines end up deployed on an inflated estimate.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .features import FEATURE_NAMES


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Rank correlation, implemented here to avoid a scipy dependency.

    Average ranks for ties, which matters: 27 of our labels are censored at
    exactly 8.0 and would otherwise get arbitrary distinct ranks.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 3:
        return float("nan")

    def ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        out = np.empty(len(v), dtype=float)
        sorted_v = v[order]
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and sorted_v[j + 1] == sorted_v[i]:
                j += 1
            out[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return out

    ra, rb = ranks(a), ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=float) - np.mean(a)
    b = np.asarray(b, dtype=float) - np.mean(b)
    denom = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


def rmse(y: Sequence[float], yhat: Sequence[float]) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def precision_at_k(
    y_true: Sequence[float], y_pred: Sequence[float], k: int = 20,
    threshold: float = 0.0,
) -> float:
    """Of the k mutations we would actually make, what fraction are improvers?

    This is the metric that matches the decision. A campaign does not care
    about global correlation; it picks the top handful of designs to express
    and test, and wants to know how many of those turn out to be good. With
    ddG < 0 meaning improved binding, we rank ascending and count hits.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return float("nan")
    k = min(k, len(y_true))
    picked = np.argsort(y_pred)[:k]
    return float(np.mean(y_true[picked] < threshold))


def enrichment_at_k(
    y_true: Sequence[float], y_pred: Sequence[float], k: int = 20,
    threshold: float = 0.0,
) -> float:
    """Precision@k divided by the base rate. 1.0 means no better than random.

    Reported because precision@k alone is uninterpretable without knowing how
    common improvers are. If 20% of mutations improve binding, a precision@20
    of 0.2 is worthless and looks respectable.
    """
    y_true = np.asarray(y_true, dtype=float)
    base = float(np.mean(y_true < threshold))
    if base <= 0:
        return float("nan")
    return precision_at_k(y_true, y_pred, k=k, threshold=threshold) / base


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
@dataclass
class FitResult:
    name: str
    spearman: float
    pearson: float
    rmse: float
    precision_at_10: float
    enrichment_at_10: float
    n: int
    folds: Dict[str, float] = field(default_factory=dict)

    def row(self) -> str:
        return (
            f"{self.name:<34s} n={self.n:4d}  rho={self.spearman:+.3f}  "
            f"r={self.pearson:+.3f}  RMSE={self.rmse:.2f}  "
            f"P@10={self.precision_at_10:.2f}  enrich={self.enrichment_at_10:.2f}"
        )


def make_model(kind: str = "gbr", seed: int = 0):
    """Construct an unfitted model. `kind` is recorded in run metadata."""
    if kind == "gbr":
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            max_depth=3,
            max_iter=300,
            learning_rate=0.05,
            min_samples_leaf=10,
            l2_regularization=1.0,
            random_state=seed,
        )
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=400, min_samples_leaf=3, random_state=seed, n_jobs=-1
        )
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    raise ValueError(f"unknown model kind {kind!r}")


def cross_validate(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    kind: str = "gbr",
    scheme: str = "group",
    n_splits: int = 5,
    seed: int = 0,
    feature_subset: Optional[Sequence[str]] = None,
) -> Tuple[FitResult, np.ndarray]:
    """Cross-validated out-of-fold predictions.

    `scheme`:
      "group"  -- GroupKFold on the complex. The honest number.
      "random" -- KFold ignoring the complex. Reported only for comparison,
                  to quantify how much leakage inflates the result.
      "logo"   -- leave exactly one complex out per fold. The strictest test,
                  and the closest analogue of "we have a new target".
    """
    from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut

    if feature_subset is not None:
        cols = [FEATURE_NAMES.index(f) for f in feature_subset]
        X = X[:, cols]

    if scheme == "group":
        splitter = GroupKFold(n_splits=n_splits).split(X, y, groups)
    elif scheme == "random":
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X)
    elif scheme == "logo":
        splitter = LeaveOneGroupOut().split(X, y, groups)
    else:
        raise ValueError(f"unknown scheme {scheme!r}")

    oof = np.full(len(y), np.nan)
    per_fold: Dict[str, float] = {}

    for fold, (train_idx, test_idx) in enumerate(splitter):
        if len(train_idx) < 20 or len(test_idx) == 0:
            continue
        model = make_model(kind, seed=seed)
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        oof[test_idx] = pred
        if len(test_idx) >= 5:
            held = sorted(set(groups[test_idx]))
            name = held[0] if len(held) == 1 else f"fold{fold}"
            per_fold[str(name)] = spearman(y[test_idx], pred)

    mask = ~np.isnan(oof)
    result = FitResult(
        name=f"{kind}/{scheme}" + ("" if feature_subset is None else "/subset"),
        spearman=spearman(y[mask], oof[mask]),
        pearson=pearson(y[mask], oof[mask]),
        rmse=rmse(y[mask], oof[mask]),
        precision_at_10=precision_at_k(y[mask], oof[mask], k=10),
        enrichment_at_10=enrichment_at_k(y[mask], oof[mask], k=10),
        n=int(mask.sum()),
        folds=per_fold,
    )
    return result, oof


def permutation_importance_grouped(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    kind: str = "gbr",
    n_splits: int = 5,
    seed: int = 0,
    repeats: int = 5,
) -> List[Tuple[str, float, float]]:
    """Drop in out-of-fold Spearman when each feature is shuffled.

    Computed on held-out folds, not on training data, and under the grouped
    split -- a feature that only helps by identifying the complex should score
    zero here, which is the whole point.

    Returns (feature, mean_drop, std_drop), largest drop first.
    """
    rng = np.random.default_rng(seed)
    baseline, _ = cross_validate(X, y, groups, kind=kind, scheme="group",
                                 n_splits=n_splits, seed=seed)

    out: List[Tuple[str, float, float]] = []
    for j, name in enumerate(FEATURE_NAMES):
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            res, _ = cross_validate(Xp, y, groups, kind=kind, scheme="group",
                                    n_splits=n_splits, seed=seed)
            drops.append(baseline.spearman - res.spearman)
        out.append((name, float(np.mean(drops)), float(np.std(drops))))

    return sorted(out, key=lambda t: -t[1])


# --------------------------------------------------------------------------
# Fitted model, for use in the design loop
# --------------------------------------------------------------------------
@dataclass
class Surrogate:
    """A fitted ddG predictor plus the contract it was trained under."""

    model: object
    feature_names: List[str]
    kind: str
    train_groups: List[str]
    cv_spearman: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        if X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"model expects {len(self.feature_names)} features, got {X.shape[1]}"
            )
        return self.model.predict(X)

    def metadata(self) -> Dict:
        return {
            "kind": self.kind,
            "feature_names": self.feature_names,
            "n_train_groups": len(self.train_groups),
            "train_groups": self.train_groups,
            "cv_spearman_grouped": self.cv_spearman,
        }

    def save(self, path: str | pathlib.Path) -> None:
        import pickle

        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump(self, handle)
        path.with_suffix(".json").write_text(json.dumps(self.metadata(), indent=2))

    @staticmethod
    def load(path: str | pathlib.Path) -> "Surrogate":
        import pickle

        with open(path, "rb") as handle:
            return pickle.load(handle)


def fit_surrogate(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str = "gbr", seed: int = 0
) -> Surrogate:
    """Fit on everything, after recording an honest grouped-CV estimate.

    The CV number is attached to the object so that whenever a prediction is
    used downstream, the quality of the thing making it travels with it. A
    score with no error bar invites being treated as a measurement.
    """
    cv, _ = cross_validate(X, y, groups, kind=kind, scheme="group", seed=seed)
    model = make_model(kind, seed=seed)
    model.fit(X, y)
    return Surrogate(
        model=model,
        feature_names=list(FEATURE_NAMES),
        kind=kind,
        train_groups=sorted(set(map(str, groups))),
        cv_spearman=cv.spearman,
    )
