"""Command line entry points.

Four subcommands, matching the four things you actually do:

    abopt scan       language-model scan of a scaffold, print the CDR map
    abopt build      assemble the AB-Bind training table
    abopt validate   run the validation report
    abopt design     run the campaign and emit a shortlist

Everything that changes a result is a flag with a recorded default, and every
run writes a manifest. The intent is that `runs/<name>/` is a complete,
self-describing record: what was run, on what commit, with what config, and
what came out.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import List, Optional, Sequence

DEFAULT_CONFIG = "config.yaml"


def _load_config(path: str | pathlib.Path) -> dict:
    path = pathlib.Path(path)
    if not path.exists():
        return {}
    import yaml

    return yaml.safe_load(path.read_text()) or {}


# --------------------------------------------------------------------------
def cmd_scan(args: argparse.Namespace) -> int:
    from .antibody import Antibody
    from .liabilities import assess
    from .plm import scan_antibody

    antibody = Antibody.from_json(args.antibody)
    print(f"{antibody.name}  antigen: {antibody.antigen}")
    print(f"  VH {len(antibody.vh)} aa   VL {len(antibody.vl)} aa")
    print()
    print(f"  {'loop':<8s} {'chain':<6s} {'range':<12s} sequence")
    for chain, name, lo, hi, seq in antibody.cdr_table():
        print(f"  {name:<8s} {chain:<6s} {f'{lo}-{hi}':<12s} {seq}")

    report = assess(antibody)
    print()
    print(f"  pI  VH {report.pi_vh:.2f}   VL {report.pi_vl:.2f}")
    print(f"  weighted liability burden {report.weighted_burden:.2f}")
    print(f"  liability counts {report.by_kind()}")
    print()
    print("  liabilities inside CDRs (position in sequence numbering):")
    for chain, label, kind, region, severity, note in report.table(cdr_only=True):
        print(f"    {label:<10s} {kind:<14s} {region:<8s} sev {severity:.1f}  {note}")

    if args.plm:
        scans = scan_antibody(
            antibody, model=args.model, mode=args.mode, cache_dir=args.cache
        )
        print()
        print("  most sensitive CDR positions by language model (mean LLR):")
        rows = []
        for chain, index in antibody.designable_positions():
            rows.append(
                (
                    float(scans[chain].sensitivity[index]),
                    chain,
                    index,
                    antibody.sequence(chain)[index],
                    antibody.region_of(chain, index),
                )
            )
        for sens, chain, index, wt, region in sorted(rows)[: args.top]:
            best = scans[chain].top_tolerated(index, k=3)
            swaps = ", ".join(f"{aa}{v:+.1f}" for aa, v in best)
            print(
                f"    {chain}:{wt}{index + 1}s {region:<8s} sens {sens:+6.2f}   "
                f"best swaps: {swaps}"
            )
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from .dataset import build

    table, _ = build(
        args.csv,
        args.structures,
        plm_model=args.model,
        plm_mode=args.mode,
        cache_dir=args.cache,
    )
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\nwrote {out}  ({len(table)} rows, {table.group.nunique()} complexes)")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from .evaluate import run

    report = run(
        args.features,
        trastuzumab_csv=args.case_study,
        seed=args.seed,
        importance_repeats=args.repeats,
    )
    if args.out:
        report.write(args.out)
        print(f"wrote {args.out}")
    return 0


def cmd_design(args: argparse.Namespace) -> int:
    import pandas as pd

    from . import campaign
    from .dataset import load_xy
    from .gates import GateCriteria
    from .surrogate import fit_surrogate

    table = pd.read_csv(args.features)
    X, y, groups = load_xy(table)

    # Exclude the scaffold's own complex from training. Designing on a target
    # whose measurements are in the training set would reproduce exactly the
    # leak the validation report exists to warn about.
    mask = groups.astype(str) != str(args.holdout) if args.holdout else slice(None)
    surrogate = fit_surrogate(X[mask], y[mask], groups[mask], kind=args.model_kind)
    print(
        f"surrogate {args.model_kind}: grouped-CV rho {surrogate.cv_spearman:+.3f}, "
        f"{len(surrogate.train_groups)} complexes"
        + (f", holding out {args.holdout}" if args.holdout else "")
    )
    print()

    criteria = GateCriteria()
    if args.max_pred_ddg is not None:
        criteria.max_pred_ddg = args.max_pred_ddg
    if args.max_mutations is not None:
        criteria.max_mutations = args.max_mutations

    result = campaign.run(
        args.antibody,
        args.structure,
        antigen_chains=list(args.antigen_chains),
        surrogate=surrogate,
        criteria=criteria,
        shortlist_size=args.shortlist,
        max_dist=args.max_dist,
        plm_model=args.model,
        plm_mode=args.mode,
        cache_dir=args.cache,
    )

    rows = result.shortlist_table()
    print()
    print("=== SHORTLIST ===")
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))
    else:
        print("no candidates passed the gates; loosen them or widen the library")

    run_dir = pathlib.Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(run_dir / "shortlist.csv", index=False)
    result.manifest.write(run_dir / "manifest.json")
    surrogate.save(run_dir / "surrogate.pkl")
    print()
    print(f"wrote {run_dir}/shortlist.csv, manifest.json, surrogate.pkl")
    print()
    print(
        "NOTE: predicted ddG magnitudes here are smaller than the model's\n"
        "held-out RMSE. Treat this as a prioritised plate to measure, not as\n"
        "a prediction of affinity. See docs/VALIDATION.md."
    )
    return 0


# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="abopt",
        description="Antibody lead-optimisation pipeline: scan, build, validate, design.",
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    sub = parser.add_subparsers(dest="command", required=True)

    common_plm = dict(model="650M", mode="masked", cache=".cache")

    p = sub.add_parser("scan", help="annotate a scaffold and score its positions")
    p.add_argument("--antibody", default="data/antibodies/trastuzumab.json")
    p.add_argument("--plm", action="store_true", help="run the language model")
    p.add_argument("--model", default=common_plm["model"], choices=["35M", "150M", "650M"])
    p.add_argument("--mode", default=common_plm["mode"], choices=["masked", "wildtype"])
    p.add_argument("--cache", default=common_plm["cache"])
    p.add_argument("--top", type=int, default=12)
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("build", help="assemble the training table from AB-Bind")
    p.add_argument("--csv", default="data/abbind/AB-Bind_experimental_data.csv")
    p.add_argument("--structures", default="data/abbind")
    p.add_argument("--out", default="data/abbind_features.csv")
    p.add_argument("--model", default="650M", choices=["35M", "150M", "650M"])
    p.add_argument("--mode", default="wildtype", choices=["masked", "wildtype"])
    p.add_argument("--cache", default=".cache")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("validate", help="run the validation report")
    p.add_argument("--features", default="data/abbind_features.csv")
    p.add_argument("--case-study", default="data/trastuzumab_spr.csv")
    p.add_argument("--out", default="docs/VALIDATION.txt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=3)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("design", help="run the campaign and emit a shortlist")
    p.add_argument("--antibody", default="data/antibodies/trastuzumab.json")
    p.add_argument("--structure", default="data/abbind/1N8Z.pdb")
    p.add_argument("--antigen-chains", nargs="+", default=["C"])
    p.add_argument("--features", default="data/abbind_features.csv")
    p.add_argument("--holdout", default="1N8Z")
    p.add_argument("--model-kind", default="rf", choices=["rf", "gbr", "ridge"])
    p.add_argument("--shortlist", type=int, default=24)
    p.add_argument("--max-dist", type=float, default=8.0)
    p.add_argument("--max-pred-ddg", type=float, default=None)
    p.add_argument("--max-mutations", type=int, default=None)
    p.add_argument("--model", default="650M", choices=["35M", "150M", "650M"])
    p.add_argument("--mode", default="masked", choices=["masked", "wildtype"])
    p.add_argument("--cache", default=".cache")
    p.add_argument("--run-dir", default="runs/latest")
    p.set_defaults(func=cmd_design)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
