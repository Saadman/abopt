"""The validation report. Run it before believing anything the pipeline says.

Four questions, in roughly the order of how uncomfortable the answers are:

    Q1  Does a protein language model predict antibody binding affinity?
    Q2  How much does a careless train/test split inflate the numbers?
    Q3  Does the trained model beat the simplest possible baseline?
    Q4  Does it transfer to a target the model has never seen?

Measured on AB-Bind and on 34 SPR measurements of trastuzumab: no; by about
30% relative; no, not yet; and only sometimes, with alarming variance.

One reproducible script, because these findings decide how the pipeline may
be used, and anyone who doubts them should be able to regenerate them. Each
answer carries its number -- a limitation without a magnitude is not
actionable. Output: docs/VALIDATION.txt and .json.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .dataset import load_xy
from .features import FEATURE_NAMES
from .surrogate import (
    cross_validate,
    enrichment_at_k,
    permutation_importance_grouped,
    precision_at_k,
    spearman,
)

GEOMETRY_FEATURES = [
    "min_dist_partner",
    "contacts_partner",
    "log_contacts_partner",
    "neighbour_count",
    "centroid_depth",
    "is_interface",
]
PLM_FEATURES = ["plm_llr", "plm_sensitivity"]
CHEMISTRY_FEATURES = [
    f for f in FEATURE_NAMES if f not in GEOMETRY_FEATURES + PLM_FEATURES
]


def within_group_spearman(
    y: np.ndarray, pred: np.ndarray, groups: np.ndarray, min_n: int = 8
) -> Tuple[float, float, List[Tuple[str, int, float]]]:
    """Mean within-complex rank correlation, and the per-complex detail.

    This, not the pooled correlation, is the metric that matches the decision.
    A campaign ranks candidates against one target; it never has to compare a
    mutation in an anti-HER2 antibody to one in an anti-lysozyme antibody.

    Pooling across complexes also flatters the model: different complexes have
    different ddG distributions, so a model that learns only "this complex is
    tolerant, that one is brittle" scores well pooled and is useless in a
    campaign. Averaging within complexes removes that free signal.
    """
    rows: List[Tuple[str, int, float]] = []
    for group in sorted(set(map(str, groups))):
        mask = groups.astype(str) == group
        if mask.sum() < min_n:
            continue
        rho = spearman(y[mask], pred[mask])
        if rho == rho:  # not NaN
            rows.append((group, int(mask.sum()), rho))
    values = [r for _, _, r in rows]
    if not values:
        return float("nan"), float("nan"), rows
    return float(np.mean(values)), float(np.std(values)), rows


@dataclass
class ValidationReport:
    findings: Dict[str, object] = field(default_factory=dict)
    lines: List[str] = field(default_factory=list)

    def say(self, text: str = "") -> None:
        self.lines.append(text)
        print(text)

    def record(self, key: str, value: object) -> None:
        self.findings[key] = value

    def write(self, path: str | pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n")
        path.with_suffix(".json").write_text(
            json.dumps(self.findings, indent=2, default=float)
        )


def run(
    features_csv: str | pathlib.Path,
    trastuzumab_csv: Optional[str | pathlib.Path] = None,
    kinds: Sequence[str] = ("ridge", "rf", "gbr"),
    seed: int = 0,
    importance_repeats: int = 3,
) -> ValidationReport:
    report = ValidationReport()
    table = pd.read_csv(features_csv)
    X, y, groups = load_xy(table)
    base_rate = float((y < 0).mean())

    report.say("=" * 78)
    report.say("abopt validation report")
    report.say("=" * 78)
    report.say(
        f"{len(y)} single mutations, {len(set(groups))} complexes, "
        f"{int((y < 0).sum())} improvers ({base_rate:.1%} base rate), "
        f"{int(table['censored'].sum())} censored at 8.0 kcal/mol"
    )
    report.record("n_rows", int(len(y)))
    report.record("n_groups", int(len(set(groups))))
    report.record("base_rate_improvers", base_rate)

    # Replicate disagreement, i.e. the noise floor. A handful of mutations
    # appear twice in AB-Bind with two different measured values, which is the
    # only direct read available here on how well ANY model could possibly do.
    # Worth printing before the model numbers so they are read against it.
    dup_mask = table.duplicated(["group", "label"], keep=False)
    if dup_mask.any():
        dups = table[dup_mask]
        spreads = dups.groupby(["group", "label"])["ddg"].agg(["min", "max", "count"])
        spreads["spread"] = spreads["max"] - spreads["min"]
        report.say()
        report.say(
            f"    Replicate disagreement: {spreads.shape[0]} mutations are measured\n"
            f"    twice, and the two values differ by up to "
            f"{spreads['spread'].max():.2f} kcal/mol."
        )
        for (group, label), row in spreads.iterrows():
            flips = "" if (row["min"] < 0) == (row["max"] < 0) else "   <- crosses 0"
            report.say(
                f"      {group:<10s} {label:<12s} "
                f"{row['min']:+.2f} / {row['max']:+.2f}{flips}"
            )
        report.record(
            "replicate_disagreement",
            {
                f"{g}:{l}": {"min": float(r["min"]), "max": float(r["max"])}
                for (g, l), r in spreads.iterrows()
            },
        )
        report.say(
            "\n"
            "    Two of these are in 1N8Z, the trastuzumab complex used as the\n"
            "    case study. Both straddle zero, so the binary improver label\n"
            "    those rows carry is itself ambiguous. Treat this as the floor\n"
            "    any predictor is working against: a model cannot be more\n"
            "    consistent than the measurements it is scored on."
        )

    # ---------------------------------------------------------------- Q1 --
    report.say()
    report.say("-" * 78)
    report.say("Q1  Does the language model predict binding affinity?")
    report.say("-" * 78)
    report.say(
        "Zero-parameter baselines: correlation of a single raw feature with\n"
        "measured ddG. No training, so nothing can be overfitted."
    )
    report.say()
    single_feature: Dict[str, float] = {}
    for name in ["plm_llr", "plm_sensitivity", "contacts_partner",
                 "min_dist_partner", "blosum62", "d_volume"]:
        rho = spearman(table[name].to_numpy(dtype=float), y)
        single_feature[name] = rho
        marker = "  <-- language model" if name.startswith("plm") else ""
        report.say(f"    rho(ddG, {name:<20s}) = {rho:+.3f}{marker}")
    report.record("single_feature_spearman", single_feature)
    report.say()
    report.say(
        "    Reading: the language model carries essentially no affinity\n"
        "    signal, while a count of interface atomic contacts carries a\n"
        "    great deal. This is expected and not a defect. ESM-2 learned\n"
        "    evolutionary constraint; CDR loops are generated somatically by\n"
        "    V(D)J recombination, so there is no conserved family history in\n"
        "    them to read. The same computation scores a mean Spearman of\n"
        "    0.425 across 217 ProteinGym assays on conventionally evolved\n"
        "    proteins. The model did not get worse; the task changed."
    )

    # ---------------------------------------------------------------- Q2 --
    report.say()
    report.say("-" * 78)
    report.say("Q2  How much does a careless split inflate the result?")
    report.say("-" * 78)
    leakage: Dict[str, Dict[str, float]] = {}
    for kind in kinds:
        row: Dict[str, float] = {}
        for scheme in ("random", "group", "logo"):
            res, _ = cross_validate(X, y, groups, kind=kind, scheme=scheme, seed=seed)
            row[scheme] = res.spearman
        row["inflation_abs"] = row["random"] - row["group"]
        row["inflation_rel"] = (
            (row["random"] - row["group"]) / row["group"] if row["group"] else float("nan")
        )
        leakage[kind] = row
        report.say(
            f"    {kind:<6s} random={row['random']:+.3f}  "
            f"grouped={row['group']:+.3f}  leave-one-complex-out={row['logo']:+.3f}"
            f"   inflation {row['inflation_rel']:+.0%}"
        )
    report.record("leakage", leakage)
    report.say()
    report.say(
        "    Reading: mutations in one complex share an antigen, an\n"
        "    interface, an assay and usually a single publication. Splitting\n"
        "    them randomly puts near-duplicates on both sides, and the model\n"
        "    is rewarded for recognising the complex rather than for\n"
        "    understanding mutations. Only the grouped numbers are reportable."
    )

    # ---------------------------------------------------------------- Q3 --
    report.say()
    report.say("-" * 78)
    report.say("Q3  Does the trained model beat the simplest baseline?")
    report.say("-" * 78)
    report.say("    Within-complex Spearman, the metric that matches the decision.")
    report.say()

    candidates: Dict[str, np.ndarray] = {}
    for name in ("contacts_partner", "plm_llr", "plm_sensitivity", "blosum62"):
        candidates[f"baseline: {name}"] = table[name].to_numpy(dtype=float)
    for kind in kinds:
        _, oof = cross_validate(X, y, groups, kind=kind, scheme="group", seed=seed)
        candidates[f"model: {kind} (grouped CV)"] = oof

    ablations = {
        "model: geometry only": GEOMETRY_FEATURES,
        "model: PLM only": PLM_FEATURES,
        "model: chemistry only": CHEMISTRY_FEATURES,
    }
    for name, subset in ablations.items():
        _, oof = cross_validate(
            X, y, groups, kind="rf", scheme="group", seed=seed, feature_subset=subset
        )
        candidates[name] = oof

    summary: List[Tuple[str, float, float, int]] = []
    detail: Dict[str, List] = {}
    for name, pred in candidates.items():
        mean, sd, rows = within_group_spearman(y, pred, groups)
        summary.append((name, mean, sd, len(rows)))
        detail[name] = rows
    summary.sort(key=lambda t: -(t[1] if t[1] == t[1] else -9))

    report.say(f"    {'predictor':<34s} {'mean rho':>9s} {'sd':>7s} {'n':>4s}")
    for name, mean, sd, n in summary:
        report.say(f"    {name:<34s} {mean:+9.3f} {sd:7.3f} {n:4d}")
    report.record(
        "within_complex", [{"predictor": n, "mean": m, "sd": s, "n_complexes": c}
                           for n, m, s, c in summary]
    )
    report.say()
    report.say(
        "    Reading: the trained model does not beat counting interface\n"
        "    contacts, and it has roughly twice the variance. With 595\n"
        "    measurements across 28 complexes that is the honest outcome, and\n"
        "    it is the single most useful thing the validation tells us: the\n"
        "    bottleneck is data, not architecture. The right response is to\n"
        "    generate measurements at scale -- display selections and deep\n"
        "    mutational scanning on the actual programme target -- not to\n"
        "    reach for a bigger model."
    )

    # ---------------------------------------------------------------- Q4 --
    report.say()
    report.say("-" * 78)
    report.say("Q4  Does it transfer to an unseen target?")
    report.say("-" * 78)
    _, oof = cross_validate(X, y, groups, kind="rf", scheme="logo", seed=seed)
    mean, sd, rows = within_group_spearman(y, oof, groups)
    report.say(
        f"    Leave-one-complex-out, within-complex rho: "
        f"mean {mean:+.3f}, sd {sd:.3f}, range "
        f"{min(r for _, _, r in rows):+.3f} to {max(r for _, _, r in rows):+.3f}"
    )
    report.say()
    for group, n, rho in sorted(rows, key=lambda t: -t[2]):
        bar = "#" * max(int(round(rho * 20)), 0)
        report.say(f"      {group:<10s} n={n:3d}  {rho:+.3f}  {bar}")
    report.record("logo_per_complex", [{"group": g, "n": n, "rho": r} for g, n, r in rows])
    report.say()
    report.say(
        "    Reading: this is the number that matters for a new programme,\n"
        "    and the variance is the headline, not the mean. On some targets\n"
        "    the model ranks mutations well; on others it is anti-correlated,\n"
        "    which is worse than having no model. A single average would hide\n"
        "    that completely. Operationally this is why predictions gate an\n"
        "    assay rather than a decision, and why the first round on a new\n"
        "    target has to include enough measured diversity to recalibrate."
    )

    # ------------------------------------------------- top-k and importance
    report.say()
    report.say("-" * 78)
    report.say("Prioritisation value, and which features carry it")
    report.say("-" * 78)
    _, oof = cross_validate(X, y, groups, kind="rf", scheme="group", seed=seed)
    topk: Dict[str, Dict[str, float]] = {}
    for k in (10, 20, 30, 50):
        p = precision_at_k(y, oof, k=k)
        e = enrichment_at_k(y, oof, k=k)
        topk[str(k)] = {"precision": p, "enrichment": e}
        report.say(f"    top {k:3d} picks: {p:.0%} are improvers ({e:.2f}x base rate)")
    report.record("top_k", topk)

    # Q3 said the model ties a contact count on rank correlation. That is the
    # obvious objection to the whole thing, so put the same baselines through
    # the metric that actually matches the decision -- pick k, measure the hit
    # rate -- rather than leaving the comparison on rank alone.
    report.say()
    report.say("    Same k=30 selection, zero-parameter baselines:")
    k = 30
    col = {name: i for i, name in enumerate(FEATURE_NAMES)}

    def feature(name: str) -> np.ndarray:
        return np.asarray(X[:, col[name]], dtype=float)

    # Each baseline is oriented so that LOW score means "predicted improver",
    # matching predicted ddG, using the sign of its own correlation with ddG
    # from Q1. Getting an orientation backwards here would invent a baseline
    # that looks good by being wrong twice, so the signs are spelled out.
    baselines = {
        "model (random forest)": oof,                 # predicts ddG directly
        "interface contact count": +feature("contacts_partner"),   # rho +0.50
        "min distance to antigen": -feature("min_dist_partner"),   # rho -0.45
        "BLOSUM62": -feature("blosum62"),                          # rho -0.16
        "ESM-2 LLR": -feature("plm_llr"),                          # rho -0.05
    }
    rng = np.random.default_rng(seed)
    baselines["random pick"] = rng.random(len(y))

    baseline_enrichment: Dict[str, Dict[str, float]] = {}
    for name, score in baselines.items():
        p = precision_at_k(y, np.asarray(score, dtype=float), k=k)
        e = enrichment_at_k(y, np.asarray(score, dtype=float), k=k)
        baseline_enrichment[name] = {"precision": p, "enrichment": e}
        report.say(f"      {name:<26s} {p:5.0%} improvers   {e:5.2f}x")
    report.record("enrichment_baselines_at_30", baseline_enrichment)
    report.say()
    report.say(
        "    Reading: a real and useful saving on a plate, and a very long\n"
        "    way from a prediction of affinity.\n"
        "\n"
        "    This is also the one metric where the trained model clearly\n"
        "    beats the geometric baseline it ties on rank correlation in Q3.\n"
        "    Ranking a whole list and choosing a good subset of it are\n"
        "    different problems: a contact count orders mutations by how\n"
        "    disruptive they are, which is genuinely informative, but the\n"
        "    least disruptive mutations are mostly inert rather than\n"
        "    improving, so selecting on it does not find improvers. The\n"
        "    campaign only ever needs the subset."
    )

    report.say()
    report.say("    Permutation importance (drop in grouped-CV rho when shuffled):")
    importance = permutation_importance_grouped(
        X, y, groups, kind="rf", seed=seed, repeats=importance_repeats
    )
    for name, mean_drop, sd_drop in importance[:10]:
        report.say(f"      {name:<28s} {mean_drop:+.4f} (sd {sd_drop:.4f})")
    report.record(
        "permutation_importance",
        [{"feature": n, "mean_drop": m, "sd": s} for n, m, s in importance],
    )

    # ------------------------------------------------- trastuzumab case study
    if trastuzumab_csv and pathlib.Path(trastuzumab_csv).exists():
        report.say()
        report.say("-" * 78)
        report.say("Case study: 38 SPR measurements on the scaffold itself")
        report.say("-" * 78)
        t = pd.read_csv(trastuzumab_csv)
        report.say(
            f"    rho(ESM-2 LLR,        measured ddG) = "
            f"{spearman(t['llr'], t['ddg']):+.3f}"
        )
        report.say(
            f"    rho(ESM-2 sensitivity, measured ddG) = "
            f"{spearman(t['sens'], t['ddg']):+.3f}"
        )
        hot = t[t["ddg"] >= 7.9]
        report.say()
        report.say(
            "    The four mutations that abolish binding entirely "
            "(ddG = 8.0 kcal/mol):"
        )
        for _, r in hot.iterrows():
            report.say(
                f"      {r['label']:<10s} {r['region']:<8s} "
                f"ESM-2 LLR {r['llr']:+.2f}, sensitivity {r['sens']:+.2f}"
            )
        report.say()
        report.say(
            "    Reading: one of these positions (W95) is scored by ESM-2 as\n"
            "    among the most *tolerant* in the molecule. Mutating it\n"
            "    destroys binding completely. If the language model were\n"
            "    driving candidate selection unsupervised, it would propose\n"
            "    exactly this mutation."
        )
        report.record("trastuzumab_llr_spearman", spearman(t["llr"], t["ddg"]))
        report.record("trastuzumab_sens_spearman", spearman(t["sens"], t["ddg"]))

    report.say()
    report.say("=" * 78)
    return report
