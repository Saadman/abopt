# Validation

Regenerate everything here with `abopt validate`. The raw output is
[VALIDATION.txt](VALIDATION.txt); the numbers below are copied from it.

Four questions, in order of how uncomfortable the answers are.

---

## Q1. Does a protein language model predict antibody binding affinity?

No.

Zero-parameter baselines — the correlation of a single raw feature with
measured ΔΔG across 595 mutations in 28 complexes. No training, so there is
nothing to overfit:

| feature | Spearman ρ with ΔΔG |
|---|---|
| ESM-2 LLR | **−0.053** |
| ESM-2 per-residue sensitivity | **+0.010** |
| interface contact count | +0.499 |
| min. distance to antigen | −0.452 |
| BLOSUM62 | −0.159 |

And on the sharpest possible test — 34 resolved SPR measurements on
trastuzumab itself, one antibody, one antigen, one assay, one lab:

| | Spearman ρ |
|---|---|
| ESM-2 LLR vs measured ΔΔG | **+0.030** |
| ESM-2 sensitivity vs measured ΔΔG | +0.239 |

Both have the *wrong sign* to be useful. If the model were predictive, lower
likelihood would mean more disruption, so ρ would be strongly negative.

The clearest single illustration. Four mutations abolish binding outright
(ΔΔG = 8.0 kcal/mol, censored):

| mutation | loop | ESM-2 LLR | sensitivity | sensitivity rank |
|---|---|---|---|---|
| `H:R50A` | CDR-H2 | −1.60 | −1.55 | 34 / 60 |
| `H:W95A` | CDR-H3 | **+0.66** | **+0.70** | **57 / 60** |
| `H:Y100aA` | CDR-H3 | −0.91 | −0.85 | 44 / 60 |
| `L:H91A` | CDR-L3 | −1.31 | −0.65 | 46 / 60 |

ESM-2 ranks `H:W95` as the **57th most sensitive of 60 CDR positions** — one
of the most *tolerant* residues in the molecule. Mutating it destroys binding
completely. An unsupervised PLM-driven design loop would propose exactly this
mutation.

### Why, and why this is not a defect

ESM-2 was trained to predict masked residues across ~65M protein sequences. It
learned evolutionary constraint — which positions are conserved because
selection kept them. CDR loops, and CDR-H3 above all, are **generated
somatically by V(D)J recombination and junctional diversity**, freshly in every
individual. There is no deep conserved family history in them to read.

The same computation, same model, same code scores a **mean Spearman of 0.425
across 217 ProteinGym deep-mutational-scanning assays** and AUROC 0.881 on
38,901 ClinVar variants. The model did not get worse. The task changed.

**Operational consequence:** use the PLM as a foldability and
framework-integrity prior, and to filter substitutions that look
biophysically implausible. Do not use it to rank affinity.

---

## Q2. How much does a careless train/test split inflate the result?

About 30%, consistently across model families.

| model | random 5-fold | GroupKFold (complex) | leave-one-complex-out | inflation |
|---|---|---|---|---|
| ridge | +0.501 | +0.385 | +0.390 | **+30%** |
| random forest | +0.562 | +0.436 | +0.432 | **+29%** |
| grad. boosting | +0.498 | +0.384 | +0.378 | **+30%** |

Mutations within one complex share an antigen, an interface, an assay protocol
and usually a single publication. A random split puts near-duplicate rows on
both sides, and the model is rewarded for recognising the complex rather than
for understanding mutations.

Only the grouped numbers are reportable. The random column exists solely to
quantify the gap — reporting one without the other is how a pipeline gets
deployed on an inflated estimate.

---

## Q3. Does the trained model beat the simplest baseline?

Not yet.

Within-complex Spearman — the metric that matches the decision, since a
campaign ranks candidates against one target and never has to compare across
targets. Pooling across complexes also flatters the model by giving it free
signal from "this complex is tolerant, that one is brittle".

| predictor | mean ρ | sd | n complexes |
|---|---|---|---|
| **baseline: interface contact count** | **+0.364** | **0.220** | 23 |
| model: random forest (grouped CV) | +0.360 | 0.413 | 24 |
| model: ridge (grouped CV) | +0.345 | 0.325 | 24 |
| model: geometry features only | +0.301 | 0.271 | 24 |
| model: gradient boosting (grouped CV) | +0.286 | 0.383 | 24 |
| model: PLM features only | +0.176 | 0.273 | 24 |
| model: chemistry features only | +0.128 | 0.307 | 24 |
| baseline: ESM-2 sensitivity | +0.068 | 0.196 | 24 |
| baseline: ESM-2 LLR | −0.007 | 0.205 | 24 |
| baseline: BLOSUM62 | −0.095 | 0.313 | 24 |

A 26-feature trained model ties a single geometric descriptor with no fitted
parameters — and carries roughly twice the variance.

This is the most useful thing the validation says: **the bottleneck is data,
not architecture.** The right response is to generate measurements at scale —
display selections and deep mutational scanning on the actual programme
target — not to reach for a bigger model. It is also why the campaign design
puts the first experimental round early and makes it informative rather than
confirmatory.

---

## Q4. Does it transfer to a target the model has never seen?

Sometimes. The variance is the headline, not the mean.

Leave-one-complex-out, within-complex ρ: mean **+0.356**, sd **0.368**, range
**+0.851 to −0.599**.

| complex | n | ρ | | complex | n | ρ |
|---|---|---|---|---|---|---|
| 1KTZ | 22 | +0.851 | | 3HFM | 22 | +0.376 |
| HM_1KTZ | 22 | +0.813 | | 3NGB | 11 | +0.305 |
| 1BJ1 | 19 | +0.703 | | 1MHP | 68 | +0.281 |
| 3NPS | 27 | +0.688 | | 1FFW | 9 | +0.201 |
| HM_2NZ9 | 16 | +0.635 | | 1VFB | 41 | +0.184 |
| 3BDY | 34 | +0.577 | | 1N8Z | 34 | +0.163 |
| HM_2NYY | 25 | +0.565 | | HM_1YY9 | 16 | −0.075 |
| 2JEL | 43 | +0.552 | | 2NYY | 9 | −0.293 |
| 3BN9 | 26 | +0.550 | | 1MLC | 11 | −0.418 |
| 1DQJ | 21 | +0.519 | | HM_3BN9 | 8 | −0.599 |
| 1AK4 | 16 | +0.514 | | | | |
| 3BE1 | 34 | +0.508 | | | | |
| 1CZ8 | 19 | +0.488 | | | | |
| 1DVF | 26 | +0.461 | | | | |

On four complexes the model is **anti-correlated** — worse than having no
model at all. A single reported average would hide that completely.

This is why predictions gate an assay rather than a decision, and why the
first round on a new target must include enough measured diversity to
recalibrate before the ranking is trusted.

---

## What the pipeline is actually worth

| picks | precision | enrichment over random |
|---|---|---|
| top 10 | 40% | 2.22× |
| top 20 | 40% | 2.22× |
| top 30 | 50% | 2.78× |
| top 50 | 46% | 2.56× |

Base rate of improvers is 18%. So roughly a **2.8× enrichment** at the top 30
— a real saving on a plate, and nothing like a prediction of affinity.

### The same selection, against zero-parameter baselines

Q3 found the model ties a contact count on rank correlation, which is the
obvious objection to the whole pipeline. Here is the same comparison under the
metric that matches the decision — pick 30, count the improvers. Every score
is oriented so that lower means "predicted improver", using the sign of its
own correlation with ΔΔG from Q1.

| selector | precision@30 | enrichment |
|---|---|---|
| **model: random forest** | **50%** | **2.78×** |
| baseline: min. distance to antigen | 17% | 0.93× |
| baseline: random pick | 17% | 0.93× |
| baseline: BLOSUM62 | 13% | 0.74× |
| baseline: interface contact count | 10% | 0.56× |
| baseline: ESM-2 LLR | 7% | 0.37× |

**This is the one metric where the trained model clearly beats the geometric
baseline it ties on rank correlation** — about 5× better, against a baseline
that is worse than random. Ranking a whole list and choosing a good subset of
it are different problems. A contact count genuinely orders mutations by how
disruptive they are, but the *least* disruptive mutations are mostly inert
rather than improving, so selecting on it finds nothing. The campaign only
ever needs the subset.

Which gives three separable claims, in descending order of support:

| claim | status |
|---|---|
| **set selection** — this plate is enriched for improvers | supported, 2.78× |
| **ordinal ranking** — variant 3 is better than variant 7 | weak, ρ = +0.16 on trastuzumab |
| **cardinal prediction** — this variant is −1.2 kcal/mol | not supported, RMSE ~2 kcal/mol |

An RMSE of 2 kcal/mol is larger than a 100-fold change in K_D, so the third
claim is not available at any sample size this project has.

### Which features carry it

Permutation importance, drop in grouped-CV ρ when a feature is shuffled,
computed on held-out folds:

| feature | Δρ |
|---|---|
| neighbour count (burial) | +0.0487 |
| ESM-2 LLR | +0.0247 |
| wildtype hydropathy | +0.0192 |
| centroid depth | +0.0174 |
| ESM-2 sensitivity | +0.0157 |
| interface contacts | +0.0147 |
| log interface contacts | +0.0133 |

Geometry and burial dominate. Note the PLM features do contribute inside the
model even though they carry no affinity signal alone — consistent with them
encoding folding tolerance rather than binding.

---

## Caveats on this report

- **595 rows, 28 complexes.** Small. Treat every number as having wide error
  bars; the per-complex spread in Q4 is the honest picture of that.
- **The measurements themselves disagree.** Three mutations appear in AB-Bind
  twice, with two different measured values:

  | complex | mutation | the two values |
  |---|---|---|
  | 1DVF | `A:Y49A` | +1.64 / +1.75 |
  | 1N8Z | `H:Y100aF` | **−0.05 / +0.82** |
  | 1N8Z | `L:H91F` | **−0.43 / +0.03** |

  Up to **0.87 kcal/mol** apart. Two of the three are in 1N8Z, the trastuzumab
  complex used as the case study, and both straddle zero — so the binary
  "improver" label those rows carry is itself ambiguous, and they sit on both
  sides of the line the enrichment metric is counting. This is the floor any
  predictor works against: a model cannot be more consistent than the
  measurements it is scored on. It is also a reminder that the right unit of
  belief here is the *set*, not the individual number.
- **27 labels are censored** at 8.0 kcal/mol, meaning "binding abolished".
  They are not measurements of exactly 8.0, which is why rank-based metrics
  are used throughout and RMSE is reported only as a magnitude check.
- **Feature-block selection in Q3 was made on the same grouped CV it reports**,
  which is mild selection bias. With this much data, nesting it would have
  left folds too small to estimate anything.
- **5 of 28 complexes use homology models** rather than crystal structures.
  The `structure_source` column retains this so the effect can be measured;
  it has not been.
