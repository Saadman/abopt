"""abopt -- a reproducible antibody lead-optimisation pipeline.

Stage map (see abopt/campaign.py for the runnable version):

    S0  scaffold + CDR annotation      antibody.py, anatomy.py
    S1  language-model substitution scan   plm.py
    S2  interface geometry             structure.py
    S3  supervised ddG surrogate       dataset.py, features.py, surrogate.py
    S4  library design + scoring       design.py
    S5  explicit stage gates           gates.py
    S6  Pareto shortlist selection     pareto.py
    S7  validation + reporting         evaluate.py

Read docs/VALIDATION.md before trusting any number this produces.
"""

__version__ = "0.1.0"
