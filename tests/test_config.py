"""config.yaml -> argparse defaults -> the run.

Regression tests. config.yaml used to be documentation only: the CLI took
--config, ignored it, and used hard-coded defaults that happened to match the
file. Nothing broke, because the numbers agreed. Pinned here so they have to.
"""

from __future__ import annotations

import textwrap

import pytest

from abopt.cli import _get, _load_config, build_parser
from abopt.gates import GateCriteria

CONFIG = textwrap.dedent(
    """
    scaffold:
      antibody: data/antibodies/other.json
      structure: data/abbind/9XYZ.pdb
      antigen_chains: [A, B]
    language_model:
      model: 150M
      scaffold_mode: wildtype
      dataset_mode: masked
      cache_dir: /tmp/abopt-cache
    training_data:
      features_out: data/other_features.csv
    surrogate:
      kind: ridge
      seed: 7
      holdout_group: 3BDY
    library:
      max_dist_to_antigen: 6.5
    gates:
      max_pred_ddg: -0.5
      max_mutations: 3
      pi_range: [5.5, 8.5]
    output:
      shortlist_size: 96
      run_dir: runs/elsewhere
    """
)


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
    return _load_config(path)


def test_dotted_lookup_falls_back(config):
    assert _get(config, "surrogate.kind", "rf") == "ridge"
    assert _get(config, "surrogate.absent", "fallback") == "fallback"
    assert _get(config, "absent.absent", 3) == 3
    # A key present but explicitly null must not shadow the fallback.
    assert _get({"a": {"b": None}}, "a.b", "fallback") == "fallback"


def test_design_defaults_come_from_config(config):
    args = build_parser(config).parse_args(["design"])
    assert args.antibody == "data/antibodies/other.json"
    assert args.structure == "data/abbind/9XYZ.pdb"
    assert args.antigen_chains == ["A", "B"]
    assert args.features == "data/other_features.csv"
    assert args.model_kind == "ridge"
    assert args.holdout == "3BDY"
    assert args.shortlist == 96
    assert args.max_dist == 6.5
    assert args.run_dir == "runs/elsewhere"
    assert args.model == "150M"


def test_scan_and_build_use_their_own_plm_modes(config):
    # Masked marginals for the single scaffold scan, wildtype marginals for
    # the 28-complex dataset build -- a real asymmetry, not an oversight.
    assert build_parser(config).parse_args(["scan"]).mode == "wildtype"
    assert build_parser(config).parse_args(["build"]).mode == "masked"


def test_flag_overrides_config(config):
    args = build_parser(config).parse_args(["design", "--shortlist", "14"])
    assert args.shortlist == 14
    assert args.model_kind == "ridge", "an override must not reset other defaults"


def test_missing_config_still_runs():
    args = build_parser({}).parse_args(["design"])
    assert args.shortlist == 24
    assert args.model_kind == "rf"
    assert args.max_dist == 8.0


def test_gates_come_from_config(config):
    criteria = GateCriteria.from_config(config)
    assert criteria.max_pred_ddg == -0.5
    assert criteria.max_mutations == 3
    assert criteria.pi_range == (5.5, 8.5)
    # Untouched fields keep their documented defaults.
    assert criteria.min_plm_llr == -8.0
    assert criteria.forbid_new_cdr_liabilities is True


def test_gates_reject_an_unknown_key():
    # The failure mode this prevents: a misspelled threshold silently falling
    # back to the default, with the manifest recording the default as though
    # it had been chosen.
    with pytest.raises(ValueError, match="max_pred_dgg"):
        GateCriteria.from_config({"gates": {"max_pred_dgg": -0.5}})


def test_gates_with_no_block_are_the_defaults():
    assert GateCriteria.from_config({}).as_dict() == GateCriteria().as_dict()
    assert GateCriteria.from_config(None).as_dict() == GateCriteria().as_dict()
