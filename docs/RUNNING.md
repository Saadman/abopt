# Running abopt

Install, then one command per stage of the design–build–test–learn cycle.
Every command below was run on a 2023 MacBook Pro (M2, CPU only) and the
timings are what it actually took.

If you only want to see the thing work, skip to
[The five-minute version](#the-five-minute-version).

---

## 1. Install

Needs Python 3.10+. 3.13 is what it is developed and CI-tested on.

```bash
git clone https://github.com/Saadman/abopt.git
cd abopt
make setup                 # .venv + core deps + pytest (no torch)
make setup-plm             # adds torch + transformers, for the PLM scan
source .venv/bin/activate
```

Or without make:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest    # core only; puts `abopt` on PATH
pip install -e ".[plm]"    # adds torch + transformers when you need S1
```

torch is an optional extra on purpose. `pytest` and `abopt scan` do not need
it, and pinning it has broken installs on Python versions newer than the pin.

Confirm it installed:

```bash
abopt --help
pytest -q                  # 55 tests, ~1.5 s, no torch required
```

The test suite deliberately avoids torch, so this works before you have
downloaded any model weights. If the tests pass, the annotation, numbering,
liability, Pareto and metric logic is all working — that is where the
correctness-critical code lives.

### Docker, if you would rather not install anything

```bash
docker build -t abopt .
docker run --rm -v $PWD/models:/models -v $PWD/runs:/app/runs abopt scan
```

The image is CPU-only on purpose and model weights are mounted rather than
baked in: ESM-2 650M is 2.5 GB and belongs in a cached volume, not in every
layer of every image. `/models` is the Hugging Face cache, `/app/runs` is
where results land on the host.

---

## 2. Get the data

```bash
make data                  # == python scripts/fetch_data.py
```

Downloads AB-Bind — 1,101 measured mutations across 32 complexes, plus the
structures — into `data/abbind/`. About 18 MB, under a minute.

Nothing in this repository is proprietary, and the AB-Bind files are fetched
rather than vendored. See [DATA.md](DATA.md) for why, and for the citation.

---

## 3. The DBTL cycle, one command at a time

The pipeline is not a predictor. It is one turn of a loop whose output is an
experiment. Here is where each command sits:

```
        ┌──────────────── DESIGN ─────────────────┐
        │                                         │
        │   abopt scan        S0  annotate CDRs   │
        │                     S1  PLM scan        │
        │                     S2  geometry        │
        │                                         │
        │   abopt design      S3  train surrogate │
        │                     S4  propose library │
        │                     S5  apply gates     │
        │                     S6  Pareto select   │
        │                     S7  write the plate │
        └────────────────────┬────────────────────┘
                             │  shortlist.csv
                             ▼
                      ┌─────────────┐
                      │    BUILD    │   order genes, express the variants
                      │  (wet lab)  │   as IgG or Fab
                      └──────┬──────┘
                             ▼
                      ┌─────────────┐
                      │    TEST     │   SPR against the antigen, same-day
                      │  (wet lab)  │   parent control on every chip
                      └──────┬──────┘
                             │  measured ddG per variant
                             ▼
        ┌──────────────── LEARN ──────────────────┐
        │                                         │
        │   abopt build       add the new rows    │
        │                     to the feature table│
        │   abopt validate    re-measure what the │
        │                     model is worth      │
        └────────────────────┬────────────────────┘
                             │
                             └──► back to `abopt design`, round 2
```

**The loop re-enters at S3, not S0.** New measurements land at S4/Learn, but
the next design cycle starts by retraining the surrogate — the scaffold
annotation (S0), the language-model scan (S1) and the interface geometry (S2)
have not changed, so they are not recomputed. In the timing log S3 and S4 are
a single fused stage for exactly this reason: the surrogate has to exist
before the library can be scored.

**The new complex becomes its own cross-validation group.** That is the whole
point of grouping by complex: round 2's honest estimate of performance on your
target is measured by holding your own target out.

---

### DESIGN, part 1 — `abopt scan`

What the molecule is, where its loops are, and what is already wrong with it.
No training, no model, no structure needed. Instant.

```bash
abopt scan
```

```
trastuzumab  antigen: HER2 / ERBB2 extracellular domain IV
  VH 120 aa   VL 107 aa

  loop     chain  range        sequence
  CDR-H1   H      31-35        DTYIH
  CDR-H2   H      50-66        RIYPTNGYTRYADSVKG
  CDR-H3   H      99-109       WGGDGFYAMDY
  CDR-L1   L      24-34        RASQDVNTAVA
  CDR-L2   L      50-56        SASFLYS
  CDR-L3   L      89-97        QQHYTTPPT

  pI  VH 7.95   VL 8.64
  weighted liability burden 13.50
  liability counts {'deamidation': 4, 'isomerisation': 5, 'oxidation': 8}

  liabilities inside CDRs (position in sequence numbering):
    H:DT31     isomerisation  CDR-H1   sev 0.3  slower isomerisation risk
    H:NG55     deamidation    CDR-H2   sev 1.0  fastest deamidation motif
    H:DS62     isomerisation  CDR-H2   sev 0.5  moderate isomerisation risk
    H:W99      oxidation      CDR-H3   sev 0.6  tryptophan oxidation
    H:DG102    isomerisation  CDR-H3   sev 0.9  Asp isomerisation to isoAsp
    H:M107     oxidation      CDR-H3   sev 0.7  Met oxidation; potency loss
    L:NT30     deamidation    CDR-L1   sev 0.4  slower deamidation risk
```

All six Kabat CDRs are recovered exactly. The stability literature
independently identifies heavy-chain **Asp102** and light-chain **Asn30** as
trastuzumab's most susceptible CDR sites; the scan finds both, from sequence
alone, in 0.1 s.

Add the language model to score every substitution at every position:

```bash
abopt scan --plm --top 10        # ~30 s cached, ~3 min on first run
```

First run downloads ESM-2 650M (2.5 GB) from Hugging Face and computes an
L×20 log-likelihood-ratio matrix. Results are cached to `.cache/` keyed on a
hash of (sequence, model, mode), so a second run is free and a changed
sequence can never pick up a stale matrix.

---

### DESIGN, part 2 — `abopt design`

Trains the surrogate, builds the library, filters it, and writes the plate.

```bash
abopt design --run-dir runs/round1
```

```
surrogate rf: grouped-CV rho +0.412, 27 complexes, holding out 1N8Z

abopt campaign
  [  0.00s] S0 load scaffold and annotate CDRs
  [  0.00s] S1 language-model scan            (cache hit)
  [  2.52s] S2 interface geometry
  [ 19.71s] S3+S4 propose and score library
         38 positions within 8.0 A -> 751 candidates
  [  0.16s] S5 stage gates
         9/751 passed all gates
           rejected   730  pred_ddg
           rejected    68  introduces CDR liability
           rejected    32  pI(VH)
           rejected    21  plm_llr
           rejected     4  liability
  [  0.00s] S6 Pareto selection

=== SHORTLIST ===
 rank      design_seq  design_author         loops  pred_ddg  liab_burden  plm_llr  n_mut  pi_vh
    1         L:S52Ds         L:S52D        CDR-L2     -0.11         13.5    -3.45      1   7.95
    2 L:S52Ds+H:K65Qs  L:S52D+H:K64Q CDR-H2,CDR-L2     -0.19         13.5    -6.36      2   6.77
    ...

wrote runs/round1/shortlist.csv, manifest.json, surrogate.pkl
```

`1N8Z` is trastuzumab's own complex, and it is held out of training. Designing
against a target whose measurements are in the training set would reproduce
exactly the leak `abopt validate` exists to warn about.

Two label columns, because two audiences need two numbering schemes.
`design_seq` is plain 1-based sequence position (`H:K65Q`); `design_author` is
the structure's author numbering, which for this complex is Kabat
(`H:K64Q`). They differ by 1 in CDR-H2 and by 4 in CDR-H3, where Kabat
inserts 100A/100B/100C. Getting this wrong is how a wet lab orders the wrong
gene, so both are written out.

#### How 751 candidates get built

```
 ~230 positions (VH 120 + VL 107)
 →  60 in the six CDR loops
 →  38 within 8 Å of the antigen            ← needs the complex structure
 →  × 19 substitutions = 722
 →  574 after forbidding C, P, M, W as destinations
 →  546 after the per-mutation ESM-2 LLR floor of −6.0   (drops 28, ~5%)
 →  + 205 doubles from the top 24 singles
 =  751 candidates
```

Doubles are built from the best singles rather than enumerated — all pairs
would be ~650,000 — and their predicted ddG is the **sum** of their two
singles. That additivity assumption is wrong in general; AB-Bind has 456
multi-mutants we do not use, because 28 complexes cannot support an epistasis
term that generalises. It is the clearest next piece of work.

#### The gates are deliberately strict

Only 9 of 751 survive the default `max_pred_ddg: -0.1`. Gates are filters, not
penalties — a candidate that fails one is not a low-ranked candidate, it is
not a candidate. To see the Pareto trade-off surface rather than a handful of
survivors, loosen the affinity gate:

```bash
abopt design --max-pred-ddg 0.6 --shortlist 14 --run-dir runs/round1_pareto
```

That passes 265 candidates, of which 23 are non-dominated across the four
objectives, and the 14 reported are a crowding-distance spread across that
front. Note the first six are tied at infinite crowding distance (they are the
boundary points on each objective) so their order among themselves is
arbitrary — rank 1 is *not* "the best binder".

Every flag override is recorded in the run manifest, so the loosened gate is
visible in the audit trail rather than lost.

#### What a run writes

```
runs/round1/
  shortlist.csv     the plate: ranked, diverse, gate-passing designs
  manifest.json     git commit + dirty flag, resolved config, SHA-256 of
                    every input file, library versions, per-stage timings,
                    candidate counts at each funnel step
  surrogate.pkl     the model, saved with the grouped-CV score measured for
                    it, so a prediction never travels without its error bar
```

---

### LEARN — `abopt build` and `abopt validate`

`build` assembles the feature table. This is the step that would absorb your
own SPR measurements in round 2.

```bash
abopt build                # ~90 s with weights cached; +2.5 GB download first time
```

For each of 1,101 AB-Bind rows: parse the mutation label, resolve it onto the
right chain of the right structure, pull the language-model score, compute
interface geometry, emit 26 features + the measured ddG + the complex id.
Writes `data/abbind_features.csv` (595 single mutants in 28 complexes).

```bash
abopt validate             # ~100 s, writes docs/VALIDATION.txt and .json
```

This is the command to run before believing anything else in the repository.
It answers four questions and reports the number for each:

| | question | answer |
|---|---|---|
| Q1 | Does a protein language model predict antibody binding affinity? | **No.** ρ = +0.03 against real SPR |
| Q2 | How much does a careless train/test split inflate the result? | **~30%**, consistently across three model families |
| Q3 | Does the trained model beat the simplest baseline? | **Not on rank.** +0.360 vs +0.364 for counting contacts |
| Q4 | Does it transfer to an unseen target? | **Sometimes.** ρ ranges +0.85 to −0.60; four complexes anti-correlated |

Full report with every table: [VALIDATION.md](VALIDATION.md).

The honest summary of what the pipeline is worth: **~2.8× enrichment** in hit
rate over picking at random (50% precision at top 30, against an 18% base
rate). That is a real saving on a plate and nothing like a prediction of
affinity. Which is why the output is a plate, and why the first experimental
round is designed to be informative rather than confirmatory.

---

## The five-minute version

```bash
make setup && source .venv/bin/activate
make data
pytest -q                                     # 55 tests
abopt scan                                    # 0.1 s — the molecule
cat docs/VALIDATION.md                        # what the model is worth
make setup-plm && make features               # adds torch, builds the table
abopt design --run-dir runs/round1            # ~30 s — the plate
column -s, -t runs/round1/shortlist.csv
```

`demo.sh` wraps the four interesting ones:

```bash
./demo.sh 1    # scan: the molecule and its liabilities
./demo.sh 2    # design: affinity-gated shortlist
./demo.sh 3    # design: Pareto front across affinity AND developability
./demo.sh 4    # the validation report
./demo.sh t    # the test suite
```

---

## Configuration

Every value that changes a result lives in `config.yaml`, and the CLI reads it
to populate the defaults you see in `--help`. A flag overrides the config for
one run only, and the override is recorded in that run's manifest.

```bash
abopt design --shortlist 48                   # one-off override
$EDITOR config.yaml                           # a change worth keeping
```

A typo in a gate threshold raises rather than falling back silently — a
misspelled gate that quietly reverts to the default, with the manifest
recording the default as though it were chosen, is the worst failure mode
available here.

Run `abopt <subcommand> --help` for the resolved value of any flag.

---

## Troubleshooting

| symptom | cause and fix |
|---|---|
| `FileNotFoundError: data/abbind_features.csv` | `make features` has not been run. `abopt design` and `abopt validate` both need the training table. |
| `FileNotFoundError: data/abbind/1N8Z.pdb` | `make data` has not been run. |
| Process aborts during the PLM scan on macOS | torch 2.15's MPS backend raises an uncatchable Objective-C exception on macOS 14. `requirements.txt` pins below it; `export ABOPT_DEVICE=cpu` forces CPU regardless. |
| First `--plm` run hangs for minutes | It is downloading 2.5 GB of ESM-2 weights. Subsequent runs read `.cache/`. |
| `no candidates passed the gates` | Expected with a strict `max_pred_ddg`. Loosen it (`--max-pred-ddg 0.6`) or widen the library (`--max-dist 10`). |
| Shortlist is shorter than `--shortlist` | The Pareto front was smaller than the plate. Not an error — it means the gates, not the budget, are binding. |
| Pipeline runs but numbering looks off by one | ANARCI is absent and the anchor fallback is in use. Install ANARCI for HMM-based numbering; the fallback recovers trastuzumab's CDRs exactly but is not guaranteed on unusual sequences. |
