# abopt

A reproducible pipeline for antibody lead optimisation: take a scaffold
antibody and a target structure, propose a ranked and diverse set of designs
that improve binding without creating developability problems, and emit a
plate to measure.

Built to be honest about what it can and cannot do. Read
[docs/VALIDATION.md](docs/VALIDATION.md) before trusting any number it
produces — the headline finding is that a protein language model does **not**
predict antibody binding affinity, measured rather than asserted.

Everything here uses public data. Nothing in this repository derives from
proprietary or client work.

---

## What problem this solves

You have an antigen and one antibody that binds it weakly — say 100 nM — and
you need a handful of leads at 1 nM or better that also express well, do not
aggregate, do not degrade on the shelf, and are not immunogenic.

That is a **constrained multi-objective search over sequence space**. There
are 60 positions in the six CDR loops of a typical Fv, so 1,140 single mutants
and about 650,000 doubles. You can make and measure a few hundred. The job of
the pipeline is to choose which few hundred, and to be clear-eyed about how
much better than random that choice actually is.

Current answer, under honest validation: about **2× enrichment** in hit rate
over picking at random. Real and useful; a very long way from predicting
affinity.

---

## Pipeline

```
                   ┌────────────────────────────────────────────┐
                   │  INPUTS (all public)                       │
                   │  • scaffold VH/VL         (JSON)           │
                   │  • complex structure      (PDB)            │
                   │  • AB-Bind measurements   (CSV + PDBs)     │
                   └────────────────┬───────────────────────────┘
                                    │
   ┌────────────────────────────────▼────────────────────────────────┐
   │ S0  scaffold + CDR annotation            anatomy.py antibody.py │
   │     ANARCI if present, else framework-anchor fallback           │
   │     → six CDR loops, 60 designable positions                    │
   ├─────────────────────────────────────────────────────────────────┤
   │ S1  language-model substitution scan                     plm.py │
   │     ESM-2 650M, masked marginals → L×20 LLR matrix              │
   │     (adapted from DeepMutate-3D, benchmarked on ProteinGym)     │
   ├─────────────────────────────────────────────────────────────────┤
   │ S2  interface geometry                             structure.py │
   │     contacts, min distance to antigen, burial proxies           │
   ├─────────────────────────────────────────────────────────────────┤
   │ S3  supervised ΔΔG surrogate      dataset.py features.py        │
   │     26 interpretable features, random forest       surrogate.py │
   │     GroupKFold on complex — never a random split                │
   ├─────────────────────────────────────────────────────────────────┤
   │ S4  library design + scoring              design.py             │
   │     singles at interface positions, doubles from the best       │
   │     objectives: ΔΔG, liabilities, plausibility, parsimony       │
   ├─────────────────────────────────────────────────────────────────┤
   │ S5  explicit stage gates                           gates.py     │
   │     hard filters, versioned in config.yaml, with audit trail    │
   ├─────────────────────────────────────────────────────────────────┤
   │ S6  Pareto shortlist                              pareto.py     │
   │     non-dominated sort + crowding distance, no weights          │
   └────────────────────────────────┬────────────────────────────────┘
                                    │
                   ┌────────────────▼───────────────────────────┐
                   │  OUTPUTS  runs/<name>/                     │
                   │  • shortlist.csv   ranked designs          │
                   │  • manifest.json   commit, config, timings │
                   │  • surrogate.pkl   model + its CV score    │
                   └────────────────────────────────────────────┘
                                    │
                        ┌───────────▼───────────┐
                        │  express • assay      │  ← the point of all of it
                        │  feed back into S3    │
                        └───────────────────────┘
```

The output is **not a molecule, it is an experiment**. Measurements come back,
the surrogate is retrained, the next round is better. That loop is the product.

---

## Quick start

```bash
make setup            # venv + dependencies
make data             # fetch AB-Bind (public)
make features         # build the training table   (~10 min, cached after)
make validate         # the validation report      → docs/VALIDATION.txt
make design           # run a campaign             → runs/latest/
make test             # 47 unit tests, no torch needed
```

Or directly:

```bash
abopt scan --plm                      # annotate the scaffold, score positions
abopt build                           # assemble the training table
abopt validate                        # reproduce every claim in docs/
abopt design --shortlist 24           # propose a plate
```

`ABOPT_DEVICE=cpu` forces CPU if your accelerator misbehaves. The language-model
scan is cached to `.cache/` keyed by a hash of (sequence, model, mode), so a
second run costs nothing and a changed sequence can never pick up a stale matrix.

---

## Worked example: trastuzumab / HER2

The scaffold is trastuzumab, chosen because it is unusually well documented —
and specifically because **the same molecule carries both a public structure
and 38 published SPR measurements**, so predictions can be checked rather than
admired. The complex is PDB 1N8Z, which is also one of AB-Bind's 32 complexes.

`abopt scan` recovers all six published Kabat CDRs exactly, and flags
trastuzumab's own developability liabilities from sequence alone:

| site | loop | liability |
|---|---|---|
| `H:DG102` | CDR-H3 | Asp-Gly isomerisation to isoAsp |
| `L:NT30`  | CDR-L1 | Asn deamidation |
| `H:NG55`  | CDR-H2 | Asn-Gly deamidation, fastest motif |
| `H:M107`  | CDR-H3 | Met oxidation |

The stability literature independently identifies heavy-chain **Asp102** and
light-chain **Asn30** as trastuzumab's most susceptible CDR sites. The scan
finds both, with no training and no structure — a motif search costing
microseconds. This is the highest return-on-effort computation in the whole
pipeline, and the part most often skipped because it is unglamorous.

Note the literature also *disagrees on the magnitude* of the Asp102 potency
effect. That is the correct way to read every liability flag: it identifies a
site that warrants an assay, not a verdict about the molecule.

---

## Design decisions, and the alternatives rejected

| Decision | Why | Alternative, and why not |
|---|---|---|
| Random forest on 26 features | 595 rows cannot support more | Deep net / GNN: would memorise at this n. The right answer at 50,000 measurements. |
| Interpretable features | A biologist has to act on the prediction | Learned embeddings: better asymptotically, unexplainable now |
| `GroupKFold` on complex | Mutations in one complex share antigen, assay, publication | Random split: inflates ρ by ~30%, measured |
| Pareto front | Returns the real trade-offs, weight-free | Weighted sum: hides alternatives, cannot reach concave regions |
| PLM as a plausibility filter only | It carries no affinity signal — measured | PLM as affinity predictor: ρ = 0.03 on real SPR data |
| Gates as hard filters | A disqualifying liability is not a low score | Penalty term: lets a bad molecule outrank a clean one |
| CPU-only Docker image | Compute is a cached one-off scan | CUDA base: larger image, no real benefit here |

---

## Honest limitations

1. **The surrogate does not beat counting interface contacts.** Within-complex
   Spearman 0.360 for the trained model against 0.364 for a single geometric
   descriptor with no parameters — and the model has twice the variance. The
   bottleneck is data, not architecture.
2. **Transfer to a new target is highly variable:** leave-one-complex-out
   within-complex ρ ranges from **+0.85 to −0.60**. On some targets the model
   is anti-correlated, which is worse than having no model. The mean hides
   this entirely.
3. **Multi-mutants are assumed additive.** AB-Bind has 456 multi-mutants we do
   not use, because 28 complexes cannot support an epistasis term that
   generalises. This is the clearest next piece of work.
4. **Geometry comes from crystal structures.** In a live campaign it would come
   from a predicted model, and prediction confidence then becomes a dominant
   risk rather than a footnote.
5. **Liabilities are motifs, not rates.** `NG` is a site where deamidation
   *can* occur; whether it does depends on structure, exposure and formulation.
6. **No immunogenicity model.** MHC-II binding prediction belongs here and is
   absent.
7. **Predicted ΔΔG magnitudes in the shortlist are smaller than the model's
   held-out RMSE (~2 kcal/mol).** The ranking is a prioritisation; the
   individual numbers should not be believed.

---

## Reproducibility

- Every run writes `manifest.json`: git commit and dirty flag, resolved config,
  Python and library versions, platform, per-stage timings, candidate counts.
- Every parameter that changes a result lives in `config.yaml`, not in code.
- Model artefacts are saved with the grouped-CV score that was measured for
  them, so a prediction never travels without its error bar.
- Fixed seeds throughout; the surrogate stores its feature-name contract and
  refuses to predict against a mismatched vector.
- 47 unit tests, torch-free so CI actually runs. They encode real bugs found
  during development: a case-sensitive insertion-code lookup that silently
  dropped every CDR-H3 insertion, and a label that read as Kabat `H:P53` when
  it meant sequence position 53 (Kabat `H:P52a`).

## Data

- **AB-Bind** — Sirin, Apgar, Bennett & Keating, *Protein Science* 25:393–409
  (2016). doi:10.1002/pro.2829
- **ESM-2** — Lin et al., *Science* 379:1123–1130 (2023)
- **Masked marginals** — Meier et al., *NeurIPS* (2021)
- **PDB 1N8Z** — Cho et al., *Nature* 421:756–760 (2003)

## Licence

MIT.
