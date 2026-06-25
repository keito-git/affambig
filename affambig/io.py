"""
affambig.io — Thin data loaders for standard annotation datasets.

Loaders for:
- GoEmotions (K=28, multilabel, ~5 annotators per instance)
- ChaosNLI (K=3 NLI labels, 100 annotators per instance)
- EmoBank (continuous VAD, multiple raters)

All loaders return annotation count matrices of shape (N, K), plus any
available metadata (instance IDs, text, etc.).  No GPU required.

File format assumptions
-----------------------
These loaders expect the data in the specific formats produced by the
preprocessing scripts in this project (e.g. goemotions_5ann_subset.parquet).
They are intentionally thin wrappers — just enough to avoid repeated
boilerplate in experiment scripts — not general-purpose data pipelines.

If the expected files do not exist, the loaders raise FileNotFoundError
with a descriptive message indicating where to obtain the data.

Note on read-only policy
------------------------
This module never writes to disk.  Paths in the MCMC old project are
accessed strictly read-only (file reading only; no modification).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np


# ---------------------------------------------------------------------------
# Named data types
# ---------------------------------------------------------------------------

class GoEmotionsData(NamedTuple):
    """GoEmotions subset with per-instance annotator counts."""
    ids: np.ndarray             # shape (N,), dtype object (string IDs)
    counts: np.ndarray          # shape (N, 28), dtype int
    soft_labels: np.ndarray     # shape (N, 28), dtype float (counts / n_ann)
    n_annotators: int           # fixed = 5 for the 5ann_subset
    labels: list[str]           # length 28, GoEmotions emotion names


class ChaosNLIData(NamedTuple):
    """ChaosNLI with per-instance annotator counts (K=3: E/N/C)."""
    uids: np.ndarray            # shape (N,), string IDs
    counts: np.ndarray          # shape (N, 3), dtype int
    soft_labels: np.ndarray     # shape (N, 3), dtype float (counts / 100)
    label_names: list[str]      # ["entailment", "neutral", "contradiction"]


class EmoBankData(NamedTuple):
    """EmoBank VAD ratings (multiple raters)."""
    ids: np.ndarray             # shape (N,), string IDs
    vad_mean: np.ndarray        # shape (N, 3), mean VAD scores
    vad_std: np.ndarray         # shape (N, 3), std over raters
    n_raters: np.ndarray        # shape (N,), number of raters per instance
    text: list[str]             # original sentences


# GoEmotions official label ordering (0-indexed)
GOEMOTIONS_LABELS: list[str] = [
    "admiration", "amusement", "anger", "annoyance", "approval",
    "caring", "confusion", "curiosity", "desire", "disappointment",
    "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness",
    "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral",
]

CHAOSNLI_LABELS: list[str] = ["entailment", "neutral", "contradiction"]


# ---------------------------------------------------------------------------
# GoEmotions loader
# ---------------------------------------------------------------------------

def load_goemotions_parquet(path: str | Path, n_annotators: int = 5) -> GoEmotionsData:
    """
    Load GoEmotions 5-annotator subset from a parquet file.

    Expected schema:
        - "id": string instance ID
        - "soft_label": list/array of length 28, float (soft labels = counts/n_ann)
          OR "counts": list/array of length 28, int

    If "counts" column is absent, counts are inferred as round(soft_label * n_annotators).

    Parameters
    ----------
    path : str | Path
        Path to the parquet file (e.g. goemotions_5ann_subset.parquet or
        goemotions_validation_soft.parquet).
    n_annotators : int
        Number of annotators per instance (default 5).

    Returns
    -------
    GoEmotionsData
    """
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError("pandas is required for load_goemotions_parquet") from e

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"GoEmotions parquet not found: {path}\n"
            "Obtain from: https://github.com/google-research/google-research/tree/master/goemotions"
            "\nPreprocess with the project's data preparation scripts."
        )

    df = pd.read_parquet(path)

    # IDs
    ids = df["id"].values if "id" in df.columns else np.arange(len(df), dtype=object)

    # Soft labels
    if "soft_label" in df.columns:
        sl = np.stack([np.asarray(x, dtype=np.float64) for x in df["soft_label"]])
    else:
        raise KeyError("Expected column 'soft_label' in GoEmotions parquet")

    # Normalize row-wise (some files may not sum to 1)
    row_sums = sl.sum(axis=1, keepdims=True)
    sl = sl / np.where(row_sums > 0, row_sums, 1.0)

    # Counts: prefer explicit column, else infer
    if "counts" in df.columns:
        counts = np.stack([np.asarray(x, dtype=np.int32) for x in df["counts"]])
    else:
        counts = np.round(sl * n_annotators).astype(np.int32)

    return GoEmotionsData(
        ids=ids,
        counts=counts,
        soft_labels=sl,
        n_annotators=n_annotators,
        labels=GOEMOTIONS_LABELS,
    )


def load_goemotions_from_counts(counts_matrix: np.ndarray, n_annotators: int = 5) -> GoEmotionsData:
    """
    Wrap a raw counts matrix in GoEmotionsData (for in-memory use).

    Parameters
    ----------
    counts_matrix : np.ndarray, shape (N, 28)
    n_annotators : int

    Returns
    -------
    GoEmotionsData
    """
    N, K = counts_matrix.shape
    sl = counts_matrix.astype(float)
    row_sums = sl.sum(axis=1, keepdims=True)
    sl = sl / np.where(row_sums > 0, row_sums, 1.0)
    ids = np.array([str(i) for i in range(N)], dtype=object)
    return GoEmotionsData(
        ids=ids,
        counts=counts_matrix.astype(np.int32),
        soft_labels=sl,
        n_annotators=n_annotators,
        labels=GOEMOTIONS_LABELS[:K],
    )


# ---------------------------------------------------------------------------
# ChaosNLI loader
# ---------------------------------------------------------------------------

def load_chaosnli(data_dir: str | Path, split: str = "snli") -> ChaosNLIData:
    """
    Load ChaosNLI annotation distributions.

    Expected directory structure (one JSONL file per split):
        <data_dir>/chaosNLI_<split>.jsonl

    Each line: JSON with fields:
        "uid": str
        "label_counter": {"e": int, "n": int, "c": int}  (out of 100)
        (optional) "example": {"sentence1": str, "sentence2": str}

    Parameters
    ----------
    data_dir : str | Path
        Directory containing chaosNLI_<split>.jsonl files.
    split : str
        One of "snli", "mnli_m", "mnli_mm", "alphanli".

    Returns
    -------
    ChaosNLIData
    """
    data_dir = Path(data_dir)
    fname = data_dir / f"chaosNLI_{split}.jsonl"
    if not fname.exists():
        raise FileNotFoundError(
            f"ChaosNLI file not found: {fname}\n"
            "Obtain from: https://github.com/easonnie/ChaosNLI"
        )

    uids: list[str] = []
    counts_list: list[list[int]] = []

    with open(fname, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            uid = obj.get("uid", "")
            lc = obj.get("label_counter", {})
            # E=entailment, N=neutral, C=contradiction
            e_cnt = int(lc.get("e", 0) or lc.get("entailment", 0))
            n_cnt = int(lc.get("n", 0) or lc.get("neutral", 0))
            c_cnt = int(lc.get("c", 0) or lc.get("contradiction", 0))
            uids.append(uid)
            counts_list.append([e_cnt, n_cnt, c_cnt])

    counts = np.array(counts_list, dtype=np.int32)
    totals = counts.sum(axis=1, keepdims=True)
    soft = counts.astype(float) / np.where(totals > 0, totals, 1.0)

    return ChaosNLIData(
        uids=np.array(uids, dtype=object),
        counts=counts,
        soft_labels=soft,
        label_names=CHAOSNLI_LABELS,
    )


# ---------------------------------------------------------------------------
# EmoBank loader
# ---------------------------------------------------------------------------

def load_emobank_csv(path: str | Path) -> EmoBankData:
    """
    Load EmoBank VAD ratings from the standard CSV format.

    Expected CSV schema (tab or comma separated):
        id, split, V.mean, V.std, A.mean, A.std, D.mean, D.std, text

    Parameters
    ----------
    path : str | Path
        Path to emobank.csv (or emobank.tsv with sep='\t').

    Returns
    -------
    EmoBankData

    Notes
    -----
    EmoBank does not provide raw annotator-level counts in the public
    release — only mean/std VAD per rater group.  Therefore `n_raters`
    is set to a constant (5, the number in the EmoBank study) for all
    instances.  For detailed per-rater analysis, contact the EmoBank
    authors for the full annotation release.
    """
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError("pandas is required for load_emobank_csv") from e

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"EmoBank CSV not found: {path}\n"
            "Obtain from: https://github.com/JULIELab/EmoBank"
        )

    # Try comma first, then tab
    df = pd.read_csv(path, sep=",")
    if "V.mean" not in df.columns:
        df = pd.read_csv(path, sep="\t")

    ids = df["id"].values if "id" in df.columns else np.arange(len(df), dtype=object)
    vad_mean = df[["V.mean", "A.mean", "D.mean"]].values.astype(float)
    vad_std = df[["V.std", "A.std", "D.std"]].values.astype(float)
    n_raters = np.full(len(df), 5, dtype=int)
    text = df["text"].tolist() if "text" in df.columns else [""] * len(df)

    return EmoBankData(
        ids=ids,
        vad_mean=vad_mean,
        vad_std=vad_std,
        n_raters=n_raters,
        text=text,
    )
