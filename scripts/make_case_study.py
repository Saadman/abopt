#!/usr/bin/env python3
"""Join ESM-2 predictions to the 38 published SPR measurements of trastuzumab.

This is the sharpest available test of whether a protein language model can
predict antibody binding affinity, because it holds everything else constant:
one antibody, one antigen, one assay (SPR), one laboratory. Any correlation or
lack of it is about the model, not about dataset heterogeneity.

Writes data/trastuzumab_spr.csv, consumed by `abopt validate`.
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from abopt.antibody import Antibody
from abopt.numbering import NumberingError, build_resolvers, resolve_label
from abopt.plm import scan_antibody

ANTIBODY = "data/antibodies/trastuzumab.json"
STRUCTURE = "data/abbind/1N8Z.pdb"
MEASUREMENTS = "data/abbind/AB-Bind_experimental_data.csv"
OUT = "data/trastuzumab_spr.csv"


def main() -> int:
    antibody = Antibody.from_json(ANTIBODY)
    scans = scan_antibody(antibody, model="650M", mode="masked", cache_dir=".cache")
    resolvers = build_resolvers(STRUCTURE, {"H": antibody.vh, "L": antibody.vl})

    frame = pd.read_csv(MEASUREMENTS, encoding="latin-1")
    singles = frame[
        (frame["#PDB"] == "1N8Z")
        & (~frame["Mutation"].astype(str).str.contains(","))
    ]

    rows = []
    skipped = 0
    for _, record in singles.iterrows():
        label = str(record["Mutation"])
        try:
            chain, index, wt, mut = resolve_label(label, resolvers)
        except NumberingError as exc:
            print(f"  skipped {label}: {exc}")
            skipped += 1
            continue
        rows.append(
            {
                "label": label,                       # Kabat, as published
                "chain": chain,
                "seq_index": index,                   # 0-based into our VH/VL
                "wt": wt,
                "mut": mut,
                "region": antibody.region_of(chain, index),
                "ddg": float(record["ddG(kcal/mol)"]),
                "censored": abs(float(record["ddG(kcal/mol)"])) >= 8.0,
                "assay": str(record.get("Assay Name", "")),
                "llr": scans[chain].llr_of(index, mut),
                "sens": float(scans[chain].sensitivity[index]),
            }
        )

    table = pd.DataFrame(rows)
    pathlib.Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(table)} measurements resolved, {skipped} skipped")
    print(f"  {int(table.censored.sum())} censored at 8.0 kcal/mol")
    print(f"  {int((table.ddg < 0).sum())} improve binding")
    return 0


if __name__ == "__main__":
    sys.exit(main())
