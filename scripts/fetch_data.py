#!/usr/bin/env python3
"""Download the public data the pipeline trains and validates on.

Everything here is public and citable. Nothing in this repository contains or
derives from proprietary data.

AB-Bind (Sirin et al., Protein Science 2016; doi:10.1002/pro.2829)
    1,101 mutations in 32 antibody-antigen and protein-protein complexes with
    measured changes in binding free energy, plus the structures.

Run from the repository root:  python scripts/fetch_data.py
"""

from __future__ import annotations

import pathlib
import sys
import urllib.request

BASE = "https://raw.githubusercontent.com/sarahsirin/AB-Bind-Database/master"
OUT = pathlib.Path("data/abbind")

CSV = "AB-Bind_experimental_data.csv"
STRUCTURES = [
    "1AK4", "1BJ1", "1CZ8", "1DQJ", "1DVF", "1FFW", "1JRH", "1JTG",
    "1KTZ", "1MHP", "1MLC", "1N8Z", "1T83", "1VFB", "1YY9", "2JEL",
    "2NY7", "2NYY", "2NZ9", "3BDY", "3BE1", "3BN9", "3HFM", "3K2M",
    "3NGB", "3NPS", "3WJJ",
    # Homology models, used where no crystal structure of the exact construct
    # exists. The dataset builder records which source each row came from.
    "HM_1KTZ", "HM_1YY9", "HM_2NYY", "HM_2NZ9", "HM_3BN9",
]


def fetch(name: str, destination: pathlib.Path) -> bool:
    if destination.exists() and destination.stat().st_size > 0:
        return False
    url = f"{BASE}/{name}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            destination.write_bytes(response.read())
        return True
    except Exception as exc:
        print(f"  FAILED {name}: {exc}", file=sys.stderr)
        return False


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"fetching AB-Bind into {OUT}/")

    downloaded = int(fetch(CSV, OUT / CSV))
    for pdb in STRUCTURES:
        downloaded += int(fetch(f"{pdb}.pdb", OUT / f"{pdb}.pdb"))

    present = len(list(OUT.glob("*.pdb")))
    print(f"  {downloaded} newly downloaded, {present} structures present")

    if not (OUT / CSV).exists():
        print("  measurement table missing; cannot continue", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
