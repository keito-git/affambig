"""
e4_emobank_ci.py  (INS-D-26-9341 revision; R2 uncertainty for VAD-MSE, VNA, Pearson r)

Estimand: model-level mean of per-instance VAD-MSE and VNA over the EmoBank test split
(N = 1,000), paired differences between models on the same instances, and Pearson r per
dimension. Unit: test sentence. Uncertainty: paired percentile bootstrap over sentences
(B = 10,000). Reference: the mean of the individual reader ratings (the perspective stated
in the paper); the reader+writer pooled reference of the submitted script is reported as a
sensitivity analysis.

Outputs: data/processed/rev1/e4_emobank_model.csv, e4_emobank_pairs.csv, e4_envlog.json
"""
from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t1ext_emobank as T  # noqa: E402  (loaders and metric definitions of the submitted analysis)

OUT = T.PJ_NEW / "data/processed/rev1"
B = 10_000
MODELS = {"vad-BERT": "vad_bert", "DeBERTa-vad": "deberta_vad", "Qwen-7B": "qwen25_7b"}


def reference(test_ids, perspective):
    files = {"reader": ["individual_reader_ratings.csv"],
             "pooled": ["individual_reader_ratings.csv", "individual_writer_ratings.csv"]}[perspective]
    r = pd.concat([pd.read_csv(T.PJ_NEW / "data/raw/emobank" / f) for f in files])
    g = r[r["id"].isin(set(test_ids))].groupby("id")[["V", "A", "D"]]
    mean, var = g.mean(), g.var(ddof=1).sum(axis=1)
    n = g.size()
    return mean.loc[test_ids].values, var.loc[test_ids].fillna(0).values, n.loc[test_ids].values


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261215)
    df = pd.read_csv(T.PJ_NEW / "data/raw/emobank/emobank.csv")
    test_ids = df[df["split"] == "test"]["id"].tolist()
    preds = {}
    for lbl, key in MODELS.items():
        pl, ids, _ = T.load_model_preds(key, T.SEEDS)
        assert ids == test_ids
        preds[lbl] = np.mean(pl, axis=0)
    idx = rng.integers(0, len(test_ids), size=(B, len(test_ids)))
    mrows, prows = [], []
    for persp in ("reader", "pooled"):
        gt, var, nr = reference(test_ids, persp)
        per = {}
        for lbl, p in preds.items():
            mse = T.compute_vad_mse(p, gt)
            vna = T.compute_vna(mse, var)
            per[lbl] = dict(mse=mse, vna=vna)
            row = dict(perspective=persp, model=lbl, N=len(gt), mean_raters=float(nr.mean()))
            for met, v in (("vad_mse", mse), ("vna", vna)):
                bs = v[idx].mean(1)
                row.update({met: v.mean(), f"{met}_lo": np.percentile(bs, 2.5), f"{met}_hi": np.percentile(bs, 97.5)})
            for d, dn in enumerate("VAD"):
                x, y = p[:, d], gt[:, d]
                r = np.corrcoef(x, y)[0, 1]
                xb, yb = x[idx], y[idx]
                xc, yc = xb - xb.mean(1, keepdims=True), yb - yb.mean(1, keepdims=True)
                with np.errstate(invalid="ignore", divide="ignore"):
                    rb = (xc * yc).sum(1) / np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
                row.update({f"r_{dn}": r, f"r_{dn}_lo": np.nanpercentile(rb, 2.5), f"r_{dn}_hi": np.nanpercentile(rb, 97.5)})
            mrows.append(row)
        for a, b in combinations(MODELS, 2):
            for met in ("mse", "vna"):
                d = per[a][met] - per[b][met]
                bs = d[idx].mean(1)
                p = min(1.0, 2 * (min((bs <= 0).sum(), (bs >= 0).sum()) + 1) / (B + 1))
                prows.append(dict(perspective=persp, model_a=a, model_b=b, metric=met, delta=d.mean(),
                                  ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), p_boot=p,
                                  d_z=d.mean() / d.std(ddof=1)))
    pd.DataFrame(mrows).to_csv(OUT / "e4_emobank_model.csv", index=False)
    pd.DataFrame(prows).to_csv(OUT / "e4_emobank_pairs.csv", index=False)
    json.dump(dict(script=__file__, B=B, runtime_s=time.time() - t0, seeds=T.SEEDS),
              open(OUT / "e4_envlog.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(mrows).round(3).to_string())
    print(pd.DataFrame(prows).round(4).to_string())


if __name__ == "__main__":
    main()
