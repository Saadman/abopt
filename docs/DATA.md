# Data provenance

Everything the pipeline trains or validates on is public and citable. Nothing
in this repository contains or derives from proprietary or client work.

## What is fetched, not committed

`make data` downloads AB-Bind from its upstream repository. It is not vendored
here, for two reasons:

1. The upstream repository carries **no explicit licence**, so redistributing
   the files verbatim is not clearly permitted. Fetching from source leaves
   the licence question where it belongs.
2. The measurement table and the structures are the inputs, not the work. A
   fetch script that names every file it pulls is a better record of what the
   model saw than a copy of those files sitting in git.

`data/abbind_features.csv` is also not committed. It is a **derived** artefact:
rebuild it with a different language model, a different structure set, or a
different CDR definition and you get the same filename with different numbers
in it. Shipping it would invite someone to trust a table they cannot trace.
The run manifest records its SHA-256 instead, so any result can be checked
against the exact table that produced it.

Consequence: a fresh clone needs `make data && make features` before
`abopt design` or `abopt validate` will run. `make features` takes about ten
minutes and needs torch. `pytest` and `abopt scan` need neither.

## Sources

### AB-Bind — the training labels

1,101 mutations in 32 antibody–antigen and protein–protein complexes, each
with an experimentally measured change in binding free energy and a
corresponding structure. After filtering to single mutants with a resolvable
label: **595 rows across 28 complexes**.

- Sirin S, Apgar JR, Bennett EM, Keating AE. *AB-Bind: antibody binding
  mutational database for computational affinity predictions.* Protein Science
  25(2):393–409, 2016. doi:[10.1002/pro.2829](https://doi.org/10.1002/pro.2829)
- Data: https://github.com/sarahsirin/AB-Bind-Database

Every row in AB-Bind carries the DOI of the publication the measurement came
from, so a label can be traced to its original assay.

Five of the 28 complexes are homology models rather than crystal structures.
The `structure_source` column retains this so the effect can be measured; it
has not been.

### trastuzumab SPR measurements — the case study

`data/trastuzumab_spr.csv` is 34 single mutants of trastuzumab with measured
ΔΔG against HER2, extracted from the AB-Bind 1N8Z entries and annotated with
the language-model scores this pipeline computes. It is committed because it
is small, fully cited, and it is the sharpest available test: one antibody,
one antigen, one assay, one lab.

This is the file behind the central negative result — ESM-2 log-likelihood
ratio correlates with measured binding at ρ = +0.03.

### ESM-2 — the language model

- Lin Z, Akin H, Rao R, et al. *Evolutionary-scale prediction of atomic-level
  protein structure with a language model.* Science 379(6637):1123–1130, 2023.
  doi:[10.1126/science.ade2574](https://doi.org/10.1126/science.ade2574)
- Weights: `facebook/esm2_t33_650M_UR50D` on Hugging Face, downloaded at first
  use and cached. Not committed, not baked into the Docker image.

Masked-marginal scoring follows:

- Meier J, Rao R, Verkuil R, et al. *Language models enable zero-shot
  prediction of the effects of mutations on protein function.* NeurIPS 2021.

### PDB 1N8Z — the complex structure

Trastuzumab Fab bound to the HER2 extracellular domain. Chains A/B are the
antibody, chain C is the antigen.

- Cho HS, Mason K, Ramyar KX, et al. *Structure of the extracellular region of
  HER2 alone and in complex with the Herceptin Fab.* Nature 421:756–760, 2003.
  doi:[10.1038/nature01392](https://doi.org/10.1038/nature01392)
- https://www.rcsb.org/structure/1N8Z

### Developability liability motifs

The motif definitions are standard and published; the severity *ordering*
follows measured pentapeptide deamidation half-lives. The specific decimal
severities and the CDR-vs-framework region weights are an asserted monotone
encoding of that ordering, normalised so that `NG` = 1.0. They are a
reviewable judgement, not a measurement — which is why `config.yaml` carries
them and why `liabilities.py` says so in as many words.

- Robinson NE, Robinson AB. *Molecular clocks.* PNAS 98(3):944–949, 2001.
  doi:[10.1073/pnas.98.3.944](https://doi.org/10.1073/pnas.98.3.944)
- Jarasch A, Koll H, Regula JT, et al. *Developability assessment during the
  selection of novel therapeutic antibodies.* Journal of Pharmaceutical
  Sciences 104(6):1885–1898, 2015.
  doi:[10.1002/jps.24430](https://doi.org/10.1002/jps.24430)

The two papers the trastuzumab case study checks its flags against — both
report modifications at the sites `abopt scan` finds from sequence alone:

- Harris RJ, Kabakoff B, Macchi FD, et al. *Identification of multiple sources
  of charge heterogeneity in a recombinant antibody.* Journal of
  Chromatography B 752(2):233–245, 2001.
  doi:[10.1016/S0378-4347(00)00548-X](https://doi.org/10.1016/S0378-4347(00)00548-X)
- Spanov B, Aboagye V, Olaleye O, et al. *Effect of trastuzumab–HER2 complex
  formation on stress-induced modifications in the CDRs of trastuzumab.*
  Frontiers in Chemistry 9:794247, 2022.
  doi:[10.3389/fchem.2021.794247](https://doi.org/10.3389/fchem.2021.794247)

Spanov et al. is also the source of the point that antigen binding *protects*
these sites: light-chain Asn30 deamidation dropped about tenfold in the
HER2-bound complex, and heavy-chain Asp102 isomerisation was not detected at
all. A motif flag is a site that warrants an assay, not a verdict.

### Numbering

- Kabat EA, Wu TT, Perry HM, et al. *Sequences of Proteins of Immunological
  Interest.* NIH Publication 91-3242, 1991.
- ANARCI, used when installed: Dunbar J, Deane CM. *ANARCI: antigen receptor
  numbering and receptor classification.* Bioinformatics 32(2):298–300, 2016.
  doi:[10.1093/bioinformatics/btv552](https://doi.org/10.1093/bioinformatics/btv552)

## Not used, and why

- **SKEMPI 2.0** (7,085 mutations, 345 complexes) is roughly six times larger
  and is the obvious next source. It is not in yet because most of it is
  protein–protein rather than antibody–antigen, so it needs a domain-shift
  analysis before the extra rows can be trusted, not just a loader.
- **OAS** (over a billion antibody sequences) is what an antibody-specific
  language model such as AbLang or AntiBERTy is trained on. That is the right
  replacement for ESM-2 here, given the negative result — ESM-2's signal is
  evolutionary conservation and CDRs are somatically generated. It is worth
  the work once there are enough labels to tell whether it helped.
- **AB-Bind's 456 multi-mutants** are excluded. 28 complexes cannot support an
  epistasis term that generalises, so doubles are scored additively instead
  and the assumption is stated rather than hidden.
