"""Protein-language-model scoring of every possible substitution.

What a protein language model is
--------------------------------
ESM-2 is a transformer trained on ~65 million protein sequences with a single
objective: hide one residue and predict it from the rest. No structures, no
labels, no function annotations. Purely "what amino acid belongs here, given
the surrounding sequence".

That turns out to be a useful thing to have learned. To predict the hidden
residue well, the model has to internalise which positions are constrained --
buried hydrophobic cores, catalytic residues, disulfide partners, binding
interfaces -- because those are the positions where the answer is predictable.
Evolution did the experiment; the model is reading the result off the data.

What we compute
---------------
For each position i and each amino acid a:

    LLR(i, a) = log P(a | context) - log P(wildtype_i | context)

The Log-Likelihood Ratio. It is negative when the model thinks the mutation is
worse than wildtype, near zero when it is indifferent, positive when the model
actually prefers the mutation. Stacking these gives an L x 20 matrix, and that
matrix is the single most useful artefact in the early stage of a campaign:
it is a complete, zero-shot, no-experiment-required opinion on every point
mutation in the molecule.

Averaging the 19 non-wildtype columns at a position gives a per-residue
*sensitivity* score -- how badly the model expects this position to tolerate
change at all. Conserved, load-bearing positions score very negative.

The honest caveat, which matters enormously for antibodies
----------------------------------------------------------
ESM-2's signal comes from evolutionary conservation. Antibody CDRs, and
CDR-H3 above all, are not products of ordinary evolution -- they are generated
somatically by V(D)J recombination and junctional diversity, freshly in every
individual. There is no deep conserved family history for the model to read.

So a low LLR inside CDR-H3 is weak evidence at best. It may mean "this
substitution breaks the molecule", or it may only mean "this sequence looks
unusual to a model trained mostly on conventionally evolved proteins". Those
are very different claims and the number does not distinguish them.

The practical consequence, which `evaluate.py` measures on real data rather
than asserting: use the PLM as a *foldability and framework-integrity* prior,
and to filter out substitutions that look biophysically implausible. Do not
use it as an affinity predictor. Affinity needs a supervised model trained on
binding measurements, which is what `surrogate.py` builds.

This module is adapted from the scoring core of DeepMutate-3D
(github.com/.../ProtScan-3D), which validated the same computation against
ProteinGym (217 deep mutational scanning assays, 696,311 variants, mean
Spearman 0.425) and ClinVar (38,901 variants, AUROC 0.881). The windowing,
masked-marginal batching and wildtype-zeroing logic are carried over
unchanged, because they were already benchmarked.
"""

from __future__ import annotations

import functools
import hashlib
import json
import pathlib
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .anatomy import AMINO_ACIDS

ScoringMode = Literal["wildtype", "masked"]

MODEL_CHOICES = {
    "35M": "facebook/esm2_t12_35M_UR50D",
    "150M": "facebook/esm2_t30_150M_UR50D",
    "650M": "facebook/esm2_t33_650M_UR50D",
}
DEFAULT_MODEL = "650M"

# ESM-2's context is 1024 tokens; minus <cls>/<eos> that is 1022 residues.
# Variable domains are ~120 residues so windowing never triggers here, but the
# code is kept so the module works unchanged on full-length chains.
WINDOW_RESIDUES = 1022
WINDOW_OVERLAP = 256
MASKED_BATCH = 8


@dataclass
class ScanResult:
    """An L x 20 LLR matrix plus the per-residue collapse of it."""

    sequence: str
    llr: np.ndarray  # (L, 20) in AMINO_ACIDS order
    sensitivity: np.ndarray  # (L,) mean of the 19 non-wildtype columns
    model: str
    mode: str

    def llr_of(self, index: int, mut: str) -> float:
        return float(self.llr[index, AMINO_ACIDS.index(mut)])

    def top_tolerated(self, index: int, k: int = 3) -> List[Tuple[str, float]]:
        """The k substitutions the model likes most at this position."""
        wt = self.sequence[index]
        row = [
            (aa, float(self.llr[index, j]))
            for j, aa in enumerate(AMINO_ACIDS)
            if aa != wt
        ]
        return sorted(row, key=lambda t: -t[1])[:k]

    def as_dict(self) -> Dict:
        return {
            "sequence": self.sequence,
            "model": self.model,
            "mode": self.mode,
            "amino_acids": AMINO_ACIDS,
            "llr": self.llr.tolist(),
            "sensitivity": self.sensitivity.tolist(),
        }


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
def resolve_device():
    """Pick an accelerator, with an environment escape hatch.

    `ABOPT_DEVICE=cpu` forces CPU. That override is not hypothetical
    defensiveness: Apple's MPS backend has shipped releases where a transformer
    forward pass aborts the whole process with an Objective-C exception, which
    no Python `try` can catch. A variable-domain scan is ~120 forward passes of
    a 650M model, which is a minute or so on CPU, so having a guaranteed-correct
    fallback path costs us very little and removes a class of demo failure.
    """
    import os

    import torch

    requested = os.environ.get("ABOPT_DEVICE", "").strip().lower()
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@functools.lru_cache(maxsize=3)
def load_model(model_id: str, device_str: str):
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForMaskedLM.from_pretrained(model_id)
    model.eval()
    model.to(torch.device(device_str))
    return tokenizer, model


def sequence_windows(n_res: int) -> List[Tuple[int, int]]:
    """Overlapping windows that fit the context, averaging the overlap.

    Scoring each interior residue in two windows and averaging avoids the
    artefact you get when a residue sits at a hard window edge with no
    downstream context to condition on.
    """
    if n_res <= WINDOW_RESIDUES:
        return [(0, n_res)]
    step = WINDOW_RESIDUES - WINDOW_OVERLAP
    starts = list(range(0, n_res - WINDOW_RESIDUES + 1, step))
    if starts[-1] + WINDOW_RESIDUES < n_res:
        starts.append(n_res - WINDOW_RESIDUES)
    return [(s, s + WINDOW_RESIDUES) for s in starts]


def _window_log_probs(model, tokenizer, chunk: str, mode: str, device):
    """Per-residue log-probability distributions for one window. (len, vocab)."""
    import torch

    encoded = tokenizer(chunk, return_tensors="pt", add_special_tokens=True)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    n_res = len(chunk)

    # ESM wraps the sequence as <cls> M V L ... <eos>, so residue 0 is token 1.
    # Computed rather than hardcoded: an off-by-one here shifts the entire
    # matrix by one residue and still looks completely plausible.
    offset = 1 if int(input_ids[0, 0]) == tokenizer.cls_token_id else 0

    if mode == "wildtype":
        # One forward pass over the intact sequence. Fast, and slightly
        # blunter, because the model can see the wildtype residue in its own
        # input and is therefore biased towards predicting it.
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        log_probs = torch.log_softmax(logits[0].float(), dim=-1)
        return log_probs[offset : offset + n_res]

    # Masked marginals (Meier et al. 2021): mask each position in turn so the
    # model cannot read the answer off its own input. Costs one forward pass
    # per residue, batched here to keep it tractable.
    collected = []
    for start in range(0, n_res, MASKED_BATCH):
        positions = list(range(start, min(start + MASKED_BATCH, n_res)))
        batch = input_ids.repeat(len(positions), 1)
        for row, pos in enumerate(positions):
            batch[row, pos + offset] = tokenizer.mask_token_id
        batch_mask = attention_mask.repeat(len(positions), 1)
        logits = model(input_ids=batch, attention_mask=batch_mask).logits
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        for row, pos in enumerate(positions):
            collected.append(log_probs[row, pos + offset])
    return torch.stack(collected)


def scan_sequence(
    sequence: str,
    model: str = DEFAULT_MODEL,
    mode: ScoringMode = "masked",
    cache_dir: Optional[str | pathlib.Path] = None,
) -> ScanResult:
    """Compute the full L x 20 LLR matrix for one chain.

    Results are cached on disk keyed by (sequence, model, mode). The cache is
    not a micro-optimisation: it is what makes the pipeline cheap to re-run
    during development and what lets the walkthrough be demonstrated without
    a GPU. The key is a hash of the inputs, so a changed sequence can never
    silently pick up a stale matrix.
    """
    import torch

    seq = sequence.strip().upper()
    model_id = MODEL_CHOICES[model]

    cache_path = None
    if cache_dir is not None:
        digest = hashlib.sha256(f"{seq}|{model_id}|{mode}".encode()).hexdigest()[:16]
        cache_path = pathlib.Path(cache_dir) / f"llr_{model}_{mode}_{digest}.json"
        if cache_path.exists():
            payload = json.loads(cache_path.read_text())
            return ScanResult(
                sequence=payload["sequence"],
                llr=np.asarray(payload["llr"], dtype=np.float32),
                sensitivity=np.asarray(payload["sensitivity"], dtype=np.float32),
                model=payload["model"],
                mode=payload["mode"],
            )

    device = resolve_device()
    tokenizer, net = load_model(model_id, str(device))

    n_res = len(seq)
    mut_index = torch.tensor(
        tokenizer.convert_tokens_to_ids(AMINO_ACIDS), device=device
    )
    wt_ids = torch.tensor(tokenizer.convert_tokens_to_ids(list(seq)), device=device)

    mutant_sum = torch.zeros(n_res, len(AMINO_ACIDS), device=device)
    wildtype_sum = torch.zeros(n_res, device=device)
    counts = torch.zeros(n_res, device=device)

    with torch.no_grad():
        for start, end in sequence_windows(n_res):
            residue_lp = _window_log_probs(net, tokenizer, seq[start:end], mode, device)
            mutant_sum[start:end] += residue_lp[:, mut_index]
            wildtype_sum[start:end] += (
                residue_lp.gather(1, wt_ids[start:end].unsqueeze(1)).squeeze(1)
            )
            counts[start:end] += 1

        counts = counts.clamp(min=1).unsqueeze(1)
        llr = (mutant_sum / counts) - (wildtype_sum.unsqueeze(1) / counts)

        # The wildtype-vs-wildtype entry is 0 by definition. Zero it
        # explicitly so the per-residue mean is over exactly 19 real
        # substitutions and not 20 with one spurious zero.
        is_wt = mut_index.unsqueeze(0) == wt_ids.unsqueeze(1)
        llr = llr.masked_fill(is_wt, 0.0)
        sensitivity = llr.sum(dim=1) / (llr.shape[1] - is_wt.sum(dim=1)).clamp(min=1)

    result = ScanResult(
        sequence=seq,
        llr=llr.detach().cpu().numpy().astype(np.float32),
        sensitivity=sensitivity.detach().cpu().numpy().astype(np.float32),
        model=model,
        mode=mode,
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result.as_dict()))

    return result


def scan_antibody(
    antibody,
    model: str = DEFAULT_MODEL,
    mode: ScoringMode = "masked",
    cache_dir: Optional[str | pathlib.Path] = None,
) -> Dict[str, ScanResult]:
    """Scan both variable domains.

    The two chains are scored independently, which is a real limitation worth
    stating out loud: ESM-2 takes one sequence, so when it scores VH it cannot
    see VL. It is therefore blind to the VH/VL interface, and blind to the
    antigen entirely. It is scoring "does this chain look like a plausible
    protein", not "does this pair bind that target".

    Concatenating the chains with a linker to fake an scFv is tempting and we
    do not do it: the model would then be scoring a molecule that does not
    exist, and the linker junction produces artefacts at exactly the CDR-L1
    and framework positions adjacent to it.
    """
    return {
        "H": scan_sequence(antibody.vh, model=model, mode=mode, cache_dir=cache_dir),
        "L": scan_sequence(antibody.vl, model=model, mode=mode, cache_dir=cache_dir),
    }
