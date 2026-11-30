"""Command line entry points.

Four subcommands, matching the four things you actually do:

    abopt scan       language-model scan of a scaffold, print the CDR map
    abopt build      assemble the AB-Bind training table
    abopt validate   run the validation report
    abopt design     run the campaign and emit a shortlist

Every value that changes a result comes from `config.yaml`, which supplies the
default for the corresponding flag; passing the flag on the command line
overrides it for that run only. So `--help` always shows the value that is
actually in force, and a run is described by (commit, config, overrides) and
nothing else. Every run writes a manifest recording all three.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any, Optional, Sequence

DEFAULT_CONFIG = "config.yaml"


def _load_config(path: str | pathlib.Path) -> dict:
    """Read config.yaml if present, else {}.

    Missing config is not an error -- every flag below also carries a literal
    fallback, so a pip-installed abopt runs from any directory. You lose the
    audit trail, not the run.
    """
    path = pathlib.Path(path)
    if not path.exists():
        return {}
    import yaml

    return yaml.safe_load(path.read_text()) or {}


def _get(config: dict, dotted: str, fallback: Any) -> Any:
    """Look up `a.b.c`, else the fallback."""
    node: Any = config
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return fallback
        node = node[key]
    return fallback if node is None else node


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

    # Gates from config; flags override for this run only, and get recorded.
    criteria = GateCriteria.from_config(getattr(args, "resolved_config", None))
    overrides = {}
    if args.max_pred_ddg is not None:
        criteria.max_pred_ddg = args.max_pred_ddg
        overrides["gates.max_pred_ddg"] = args.max_pred_ddg
    if args.max_mutations is not None:
        criteria.max_mutations = args.max_mutations
        overrides["gates.max_mutations"] = args.max_mutations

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
        config_path=getattr(args, "config_path", None),
        cli_overrides=overrides,
        features_path=args.features,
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
def build_parser(config: Optional[dict] = None) -> argparse.ArgumentParser:
    """Build the CLI with defaults resolved from `config`.

    config.yaml holds the scientific decisions and is version-controlled; a
    flag is a one-off override, recorded in the manifest. Fallbacks are
    spelled out here too, so this function tells you what the pipeline does
    without config.yaml open beside it.
    """
    config = config or {}
    cfg = lambda dotted, fallback: _get(config, dotted, fallback)  # noqa: E731

    parser = argparse.ArgumentParser(
        prog="abopt",
        description="Antibody lead-optimisation pipeline: scan, build, validate, design.",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="YAML file supplying the defaults below (default: %(default)s)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    model_choices = ["35M", "150M", "650M"]
    mode_choices = ["masked", "wildtype"]
    plm_model = cfg("language_model.model", "650M")
    cache_dir = cfg("language_model.cache_dir", ".cache")
    scaffold_mode = cfg("language_model.scaffold_mode", "masked")
    dataset_mode = cfg("language_model.dataset_mode", "wildtype")
    antibody = cfg("scaffold.antibody", "data/antibodies/trastuzumab.json")
    features = cfg("training_data.features_out", "data/abbind_features.csv")

    # -- scan ------------------------------------------------------------
    p = sub.add_parser(
        "scan",
        help="annotate a scaffold and score its positions  [DBTL: Design, stage S0-S2]",
    )
    p.add_argument("--antibody", default=antibody)
    p.add_argument("--plm", action="store_true", help="run the language model (S1)")
    p.add_argument("--model", default=plm_model, choices=model_choices)
    p.add_argument("--mode", default=scaffold_mode, choices=mode_choices)
    p.add_argument("--cache", default=cache_dir)
    p.add_argument("--top", type=int, default=12)
    p.set_defaults(func=cmd_scan)

    # -- build -----------------------------------------------------------
    p = sub.add_parser(
        "build",
        help="assemble the training table from AB-Bind  [DBTL: Learn, stage S3 inputs]",
    )
    p.add_argument(
        "--csv", default=cfg("training_data.csv", "data/abbind/AB-Bind_experimental_data.csv")
    )
    p.add_argument("--structures", default=cfg("training_data.structures", "data/abbind"))
    p.add_argument("--out", default=features)
    p.add_argument("--model", default=plm_model, choices=model_choices)
    p.add_argument("--mode", default=dataset_mode, choices=mode_choices)
    p.add_argument("--cache", default=cache_dir)
    p.set_defaults(func=cmd_build)

    # -- validate --------------------------------------------------------
    p = sub.add_parser(
        "validate",
        help="measure what the model is worth  [DBTL: Learn, honest evaluation]",
    )
    p.add_argument("--features", default=features)
    p.add_argument("--case-study", default="data/trastuzumab_spr.csv")
    p.add_argument("--out", default="docs/VALIDATION.txt")
    p.add_argument("--seed", type=int, default=cfg("surrogate.seed", 0))
    p.add_argument("--repeats", type=int, default=3)
    p.set_defaults(func=cmd_validate)

    # -- design ----------------------------------------------------------
    p = sub.add_parser(
        "design",
        help="propose the plate to make  [DBTL: Design -> Build, stages S3-S7]",
    )
    p.add_argument("--antibody", default=antibody)
    p.add_argument("--structure", default=cfg("scaffold.structure", "data/abbind/1N8Z.pdb"))
    p.add_argument("--antigen-chains", nargs="+", default=cfg("scaffold.antigen_chains", ["C"]))
    p.add_argument("--features", default=features)
    p.add_argument("--holdout", default=cfg("surrogate.holdout_group", "1N8Z"))
    p.add_argument(
        "--model-kind", default=cfg("surrogate.kind", "rf"), choices=["rf", "gbr", "ridge"]
    )
    p.add_argument("--shortlist", type=int, default=cfg("output.shortlist_size", 24))
    p.add_argument(
        "--max-dist", type=float, default=cfg("library.max_dist_to_antigen", 8.0)
    )
    p.add_argument(
        "--max-pred-ddg",
        type=float,
        default=None,
        help="override gates.max_pred_ddg from config.yaml for this run",
    )
    p.add_argument(
        "--max-mutations",
        type=int,
        default=None,
        help="override gates.max_mutations from config.yaml for this run",
    )
    p.add_argument("--model", default=plm_model, choices=model_choices)
    p.add_argument("--mode", default=scaffold_mode, choices=mode_choices)
    p.add_argument("--cache", default=cache_dir)
    p.add_argument("--run-dir", default=cfg("output.run_dir", "runs/latest"))
    p.set_defaults(func=cmd_design)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    # Two passes: we need --config before we can build the parser it
    # configures. parse_known_args ignores the subcommand it hasn't seen yet.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=DEFAULT_CONFIG)
    known, _ = pre.parse_known_args(argv)

    config = _load_config(known.config)
    parser = build_parser(config)
    args = parser.parse_args(argv)
    args.resolved_config = config
    args.config_path = known.config
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
