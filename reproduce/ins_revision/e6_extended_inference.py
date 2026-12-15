"""
e6_extended_inference.py  (INS-D-26-9341 revision; R1-5 scoring/adaptation confound, single SER model)

Extends the paired inference of e2 to
  (A) GoEmotions test (N = 1,546): Qwen scoring conventions (first token, full label sequence,
      option letter) and a 2 x 2 adaptation design
          zero-shot encoder  : roberta-large-mnli NLI zero-shot
          adapted encoder    : roberta-base fine-tuned on soft labels (3 seeds)
          zero-shot LLM      : Qwen2.5-7B-Instruct, full-label-sequence scoring
          adapted LLM        : Qwen2.5-7B-Instruct + LoRA on soft labels (2 seeds)
  (B) CREMA-D audio-only ratings: four SUPERB SER models, all 6 pairs.

Inference is identical to e2: per-instance scores, two-stage hierarchical bootstrap
(seeds/runs, then instances; same instance draw for both models), B = 10,000,
two-sided bootstrap p value, Holm within each family. Families:
  GoEmotions scoring family    : 3 pairs among Qwen scoring conventions
  GoEmotions adaptation family : 4 simple contrasts + the interaction contrast
  CREMA-D SER family           : 6 pairs
Inputs : data/processed/rev1/gpu_out/*.npz, data/raw/crema_d/tabulatedVotes.csv
Outputs: data/processed/rev1/e6_*.csv, e6_envlog.json
"""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e2_paired_inference as E2  # noqa: E402

PJ = E2.PJ
OUT = PJ / "data/processed/rev1"
GPU = OUT / "gpu_out"
B = 10_000
SEED = 20261216
METS = ["sshell", "jsd_align"]


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


class Booter:
    """Two-stage hierarchical bootstrap with a shared instance draw."""

    def __init__(self, n: int, rng: np.random.Generator):
        self.rng = rng
        self.inst = rng.integers(0, n, size=(B, n))
        self.run_cache: dict[int, np.ndarray] = {}

    def runs(self, r: int) -> np.ndarray:
        if r not in self.run_cache:
            self.run_cache[r] = self.rng.integers(0, r, size=(B, r))
        return self.run_cache[r]

    def means(self, arr_rn: np.ndarray) -> np.ndarray:
        r = arr_rn.shape[0]
        if r == 1:
            return arr_rn[0][self.inst].mean(axis=1)
        ri = self.runs(r)
        # mean over resampled runs of the per-instance score, then over resampled instances
        return np.array([arr_rn[ri[b]].mean(axis=0)[self.inst[b]].mean() for b in range(B)])


def model_table(scores, bt, dataset):
    rows, boots = [], {}
    for m, d in scores.items():
        for met in METS:
            a = d[met]
            bm = bt.means(a)
            boots[(m, met)] = bm
            rows.append(dict(dataset=dataset, model=m, metric=met, n_runs=a.shape[0], N=a.shape[1], mean=a.mean(),
                             ci_lo=np.percentile(bm, 2.5), ci_hi=np.percentile(bm, 97.5),
                             between_run_sd=a.mean(1).std(ddof=1) if a.shape[0] > 1 else 0.0))
    return rows, boots


def contrast(scores, boots, bt, dataset, family, label, plus, minus):
    """Contrast = mean(plus models) - mean(minus models); plus/minus are lists of model names."""
    rows = []
    for met in METS:
        da = sum(scores[m][met].mean(0) for m in plus) / len(plus) - sum(scores[m][met].mean(0) for m in minus) / len(minus)
        bd = sum(boots[(m, met)] for m in plus) / len(plus) - sum(boots[(m, met)] for m in minus) / len(minus)
        delta = da.mean()
        p = min(1.0, 2 * (min(np.sum(bd <= 0), np.sum(bd >= 0)) + 1) / (B + 1))
        row = dict(dataset=dataset, family=family, contrast=label, metric=met, N=len(da), delta=delta,
                   ci_lo=np.percentile(bd, 2.5), ci_hi=np.percentile(bd, 97.5), p_boot=p, d_z=delta / da.std(ddof=1))
        if len(plus) == 1 and len(minus) == 1:
            a, b = scores[plus[0]][met].mean(0), scores[minus[0]][met].mean(0)
            row["d_av"] = delta / np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
        rows.append(row)
    return rows


def load_gpu(stem: str, ids: list[str]) -> np.ndarray | None:
    f = GPU / f"{stem}_test1546.npz"
    if not f.exists():
        return None
    d = np.load(f, allow_pickle=True)
    id2 = {k: i for i, k in enumerate(d["ids"])}
    return d["probs"][[id2[k] for k in ids]].astype(float)


def goemotions(rng):
    common, counts, preds = E2.load()
    extra = {"Qwen2.5-7B (full sequence)": [load_gpu("qwen_fullseq", common)],
             "Qwen2.5-7B (option letter)": [load_gpu("qwen_option", common)],
             "NLI zero-shot": [load_gpu("nli_zeroshot", common)],
             "RoBERTa-base fine-tuned": [load_gpu(f"roberta_ft_seed{s}", common) for s in (1, 2, 3)],
             "Qwen2.5-7B LoRA": [load_gpu(f"qwen_ft_seed{s}", common) for s in (1, 2)]}
    preds = {"RoBERTa (public checkpoint)": preds.pop("RoBERTa"), "Qwen2.5-7B (first token)": preds.pop("Qwen2.5-7B"), **preds}
    for k, v in extra.items():
        v = [x for x in v if x is not None]
        if v:
            preds[k] = v
        else:
            print("missing:", k)
    scores = {m: {met: np.stack([E2.metrics(counts, p)[met] for p in runs]) for met in METS} for m, runs in preds.items()}
    bt = Booter(len(common), rng)
    mrows, boots = model_table(scores, bt, "GoEmotions")
    crows = []
    sc = ["Qwen2.5-7B (first token)", "Qwen2.5-7B (full sequence)", "Qwen2.5-7B (option letter)"]
    for a, b in combinations([m for m in sc if m in scores], 2):
        crows += contrast(scores, boots, bt, "GoEmotions", "scoring", f"{a} - {b}", [a], [b])
    zE, aE, zL, aL = "NLI zero-shot", "RoBERTa-base fine-tuned", "Qwen2.5-7B (full sequence)", "Qwen2.5-7B LoRA"
    if all(m in scores for m in (zE, aE, zL, aL)):
        crows += contrast(scores, boots, bt, "GoEmotions", "adaptation", "Adaptation effect, encoder", [aE], [zE])
        crows += contrast(scores, boots, bt, "GoEmotions", "adaptation", "Adaptation effect, LLM", [aL], [zL])
        crows += contrast(scores, boots, bt, "GoEmotions", "adaptation", "Architecture effect, zero-shot (encoder - LLM)", [zE], [zL])
        crows += contrast(scores, boots, bt, "GoEmotions", "adaptation", "Architecture effect, adapted (encoder - LLM)", [aE], [aL])
        crows += contrast(scores, boots, bt, "GoEmotions", "adaptation", "Main effect of adaptation", [aE, aL], [zE, zL])
        crows += contrast(scores, boots, bt, "GoEmotions", "adaptation", "Main effect of architecture", [aE, zE], [aL, zL])
        # interaction: (aE - zE) - (aL - zL) = mean(aE, zL) - mean(zE, aL) times 2
        r = contrast(scores, boots, bt, "GoEmotions", "adaptation", "Interaction (x2 scale removed)", [aE, zL], [zE, aL])
        for x in r:
            x["delta"] *= 2; x["ci_lo"] *= 2; x["ci_hi"] *= 2
        crows += r
    if "RoBERTa-base fine-tuned" in scores:
        crows += contrast(scores, boots, bt, "GoEmotions", "replication", "Public RoBERTa - own RoBERTa-base",
                          ["RoBERTa (public checkpoint)"], ["RoBERTa-base fine-tuned"])
    cons = (counts > 0).sum(1) == 1
    return mrows, crows, dict(N=len(common), consensus_frac=float(cons.mean()))


def cremad(rng):
    files = sorted(GPU.glob("ser_*_cremad.npz"))
    files = [f for f in files if "smoke" not in f.name]
    if not files:
        print("no SER outputs yet")
        return [], [], {}
    df = pd.read_csv(PJ / "data/raw/crema_d/tabulatedVotes.csv")
    df = df[df["Unnamed: 0"].astype(str).str[0] == "1"].set_index("fileName")
    # SUPERB ER label names -> CREMA-D vote columns
    lab2col = {"neu": "N", "hap": "H", "ang": "A", "sad": "S"}
    preds, names = {}, None
    for f in files:
        d = np.load(f, allow_pickle=True)
        cols = [lab2col[str(l)[:3].lower()] for l in d["label_names"]]
        fn = list(d["file_names"])
        if names is None:
            names = [n for n in fn if n in df.index]
        idx = {k: i for i, k in enumerate(fn)}
        p = d["probs"][[idx[n] for n in names]]
        order = [cols.index(c) for c in ("A", "H", "N", "S")]
        preds[f.stem.replace("ser_", "").replace("_cremad", "")] = p[:, order]
    counts = df.loc[names, ["A", "H", "N", "S"]].values.astype(float)
    keep = counts.sum(1) > 0
    counts = counts[keep]
    preds = {k: v[keep] for k, v in preds.items()}
    full = df.loc[names, ["A", "D", "F", "H", "N", "S"]].values[keep]
    scores = {m: {met: E2.metrics(counts, p)[met][None, :] for met in METS} for m, p in preds.items()}
    bt = Booter(len(counts), rng)
    mrows, boots = model_table(scores, bt, "CREMA-D")
    crows = []
    for a, b in combinations(list(scores), 2):
        crows += contrast(scores, boots, bt, "CREMA-D", "SER", f"{a} - {b}", [a], [b])
    cons = (counts > 0).sum(1) == 1
    info = dict(N=int(keep.sum()), N_dropped_no_4class_vote=int((~keep).sum()), consensus_frac_4class=float(cons.mean()),
                share_votes_in_4class=float(counts.sum() / full.sum()), mean_raters=float(full.sum(1).mean()))
    return mrows, crows, info


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    m1, c1, i1 = goemotions(rng)
    m2, c2, i2 = cremad(rng)
    cr = pd.DataFrame(c1 + c2)
    for (ds, fam, met), g in cr.groupby(["dataset", "family", "metric"]):
        cr.loc[g.index, "p_holm"] = holm(g["p_boot"].values)
    cr["distinguishable"] = (cr["p_holm"] < 0.05) & ((cr["ci_lo"] > 0) | (cr["ci_hi"] < 0))
    pd.DataFrame(m1 + m2).to_csv(OUT / "e6_model_scores.csv", index=False)
    cr.to_csv(OUT / "e6_contrasts.csv", index=False)
    json.dump(dict(script=__file__, utc=datetime.now(timezone.utc).isoformat(), runtime_s=time.time() - t0, B=B, seed=SEED,
                   goemotions=i1, cremad=i2, python=sys.version, numpy=np.__version__, platform=platform.platform()),
              open(OUT / "e6_envlog.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(m1 + m2).round(4).to_string())
    print(cr.round(4).to_string())
    print(i1, i2)


if __name__ == "__main__":
    main()
